// Derived from the Academy Color Encoding System (ACES) 2.0 transforms in `aces-aswf/aces-core` and
// `aces-aswf/aces-output`, rewritten in Swift and Metal for PrismColor. See NOTICE.
// Copyright Contributors to the ACES Project.
// SPDX-License-Identifier: Apache-2.0

import CoreGraphics
import Foundation
import ImageIO
import Metal
import PrismColorCore
import PrismColorMetal
import Testing
import simd

// Accuracy budgets follow docs/video.md "Accuracy budgets". Display-linear output in cd/m² is absolute
// luminance: relative error above a floor of 1% of the preset's peak, absolute error below it. Scene AP0 is
// relative error above 0.01 and absolute below. Encoded signals are code values at 12 bits, SDR output is
// also ΔE00, and round trips are the maximum absolute error in the starting domain (display cd/m²). Each
// budget states the value measured on this implementation (Apple M1 Pro, video compile options).

// MARK: - Helpers

/// Runs a plan through the fused `samples` pipeline with the video compile options.
private func onDevice(_ stages: [TransformStage], _ inputs: [SIMD3<Double>]) throws -> [SIMD3<Double>] {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let queue = try #require(device.makeCommandQueue())
    let plan = try TransformPlan(inputs: 3, stages: stages)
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

/// The CPU `Double` reference of a plan.
private func onCPU(_ stages: [TransformStage], _ inputs: [SIMD3<Double>]) throws -> [SIMD3<Double>] {
    let plan = try TransformPlan(inputs: 3, stages: stages)
    return try inputs.map { rgb in
        let v = try plan.referenceEvaluate(SIMD4(rgb, 0))
        return SIMD3(v.x, v.y, v.z)
    }
}

private struct Random {
    var state: UInt64 = 0x9E37_79B9_7F4A_7C15
    mutating func next() -> Double {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return Double(state >> 11) / Double(1 << 53)
    }
}

private let ap0ToAP1 = ACESPrimaries.ap1.rgbToXYZ.inverse * ACESPrimaries.ap0.rgbToXYZ
private let ap1ToAP0 = ap0ToAP1.inverse

/// Scene AP0: a neutral ramp over the full exposure range (2^-16 to 2^14, past every forward limit), AP1 and
/// AP0 primaries and secondaries (the AP0 ones lie outside AP1) over 15 stops, and random colors with and
/// without negative channels, from deep shadow to far above the forward limit.
private func sceneColors() -> [SIMD3<Double>] {
    var random = Random()
    var colors = [SIMD3<Double>]()
    for k in 0...480 { colors.append(SIMD3(repeating: exp2(Double(k) / 16 - 16))) }
    let corners: [SIMD3<Double>] = [[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1]]
    for corner in corners {
        for k in 0...60 {
            let exposure = exp2(Double(k) / 4 - 10)
            colors.append(ap1ToAP0 * corner * exposure)
            colors.append(corner * exposure)
        }
    }
    for _ in 0..<3000 {
        let exposure = exp2(random.next() * 26 - 14)
        colors.append(SIMD3(random.next(), random.next(), random.next()) * exposure)
    }
    for _ in 0..<1000 {
        let exposure = exp2(random.next() * 20 - 10)
        colors.append((SIMD3(random.next(), random.next(), random.next()) * 1.5 - 0.5) * exposure)
    }
    return colors
}

/// Display-linear RGB in cd/m² inside the display's limiting gamut: limiting RGB in [0, peak] (the neutral
/// axis, the cube's faces and its interior, denser toward black), white-scaled and converted to the encoding
/// primaries.
private func displayColors(_ t: ACESOutputTransform) -> [SIMD3<Double>] {
    var random = Random(state: 0x1234_5678_9ABC_DEF1)
    let peak = t.peakLuminance / 100
    var limiting = [SIMD3<Double>]()
    for k in 0...200 { limiting.append(SIMD3(repeating: peak * pow(Double(k) / 200, 3))) }
    for _ in 0..<3000 {
        var c = SIMD3(random.next(), random.next(), random.next())
        c = c * c * c
        switch Int(random.next() * 4) {
        case 0: c[Int(random.next() * 3)] = 0
        case 1: c[Int(random.next() * 3)] = 1
        default: break
        }
        limiting.append(c * peak)
    }
    return limiting.map { simd_max(t.limitToDisplay * ($0 * t.whiteScale), .zero) * 100 }
}

/// Relative error above `floor` and absolute error below it, per channel (docs/video.md "Accuracy budgets").
private func worstError(_ a: [SIMD3<Double>], _ b: [SIMD3<Double>], floor: Double) -> (relative: Double, absolute: Double) {
    var relative = 0.0, absolute = 0.0
    for (x, y) in zip(a, b) {
        for i in 0..<3 {
            let error = abs(x[i] - y[i])
            if abs(y[i]) >= floor { relative = max(relative, error / abs(y[i])) } else { absolute = max(absolute, error) }
        }
    }
    return (relative, absolute)
}

private func largestDifference(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> Double { simd_reduce_max(simd_abs(a - b)) }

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

/// CIELAB of display-linear RGB relative to the 100 cd/m² white, through the encoding primaries' D65 → D50
/// Bradford matrix.
private func lab(_ rgb: SIMD3<Double>, _ encoding: ACESDisplayEncoding) throws -> Lab {
    let p = encoding.primaries
    let linear = try RGBEncoding(red: p.red, green: p.green, blue: p.blue, tone: GrayEncoding(white: p.white, transfer: .gamma(1)))
    return Colorimetry.lab(linear.toD50 * rgb)
}

// MARK: - Presets

/// Every preset carries the parameters of its Academy file (aces-output 6d8f907): peak, limiting primaries
/// and creative white, encoding primaries, transfer and white scaling, and builds into a valid plan stage in
/// both directions.
@Test func presetDefinitions() throws {
    #expect(ACESOutputPreset.allCases.count == 13)
    let d65 = Chromaticity.d65
    for preset in ACESOutputPreset.allCases {
        let name = preset.academyName
        #expect(preset.transformID() == "urn:ampas:aces:transformId:v2.0:Output.Academy.\(name).a2.v1")
        #expect(preset.transformID(inverse: true) == "urn:ampas:aces:transformId:v2.0:InvOutput.Academy.\(name).a2.v1")
        let t = try ACESOutputTransform.preset(preset)
        #expect(t.peakLuminance == Double(name.split(separator: "_")[1].dropLast(3))!)
        #expect(t.limitingPrimaries.white == (name.hasPrefix("Rec709-D60") || name.hasPrefix("P3-D60") ? .acesWhite : d65))
        #expect(t.encoding.primaries.white == d65)
        #expect(t.scalesWhite == name.contains("-D60_"))
        #expect(t.behavior == .v1 && !t.inverse && t.reversed().inverse && t.reversed().reversed() == t)
        let limitingRed = t.limitingPrimaries.red, encodingRed = t.encoding.primaries.red
        #expect(limitingRed == (name.hasPrefix("Rec709") ? Chromaticity(0.64, 0.33) : name.hasPrefix("P3") ? Chromaticity(0.68, 0.32) : Chromaticity(0.708, 0.292)))
        #expect(encodingRed == (name.contains("in_Rec709") ? Chromaticity(0.64, 0.33) : name.contains("in_P3") ? Chromaticity(0.68, 0.32) : Chromaticity(0.708, 0.292)))
        let transfer: ACESDisplayTransfer =
            name.hasSuffix("BT1886") ? .bt1886 : name.hasSuffix("sRGB-Piecewise") ? .sRGBPiecewise : name.hasSuffix("HLG") ? .hlg : .pq
        #expect(t.encoding.transfer == transfer)
        // D65 presets keep the scale at 1; D60 presets scale the creative white's largest channel to 1.
        let white = t.limitToDisplay * SIMD3(repeating: 1)
        #expect(t.whiteScale == (t.scalesWhite ? 1 / white.max() : 1))
        if !t.scalesWhite { #expect(close(white, SIMD3(repeating: 1), relative: 1e-12)) }
        #expect(t == (try ACESOutputTransform(
            peakLuminance: t.peakLuminance, limitingPrimaries: t.limitingPrimaries, encoding: t.encoding,
            scalesWhite: t.scalesWhite)))
        for stage in [TransformStage.aces2Output(t), .aces2Output(t.reversed())] {
            #expect(try TransformPlan(inputs: 3, stages: [stage] + t.encoding.encodingStages).outputs == 3)
        }
    }
    #expect(throws: ACESOutputTransformError.peakAboveEncoding(peak: 2000, limit: 1000)) {
        try ACESOutputTransform(
            peakLuminance: 2000, limitingPrimaries: ACESOutputPreset.p3D65_1000nit_in_Rec2100D65_HLG.limitingPrimaries,
            encoding: ACESOutputPreset.p3D65_1000nit_in_Rec2100D65_HLG.encoding)
    }
    #expect(throws: ACESOutputTransformError.self) {
        try ACESOutputTransform(
            peakLuminance: 20, limitingPrimaries: .ap1, encoding: ACESOutputPreset.p3D65_500nit_in_Rec2100D65_ST2084.encoding)
    }
    #expect(throws: (any Error).self) {
        try TransformPlan(inputs: 1, stages: [.aces2Output(.preset(.rec709D65_100nit_in_Rec709D65_BT1886))])
    }
}

/// The display encodings as the CTL evaluates them (lib/Lib.Academy.DisplayEncoding.ctl): BT.1886 with zero
/// black, the continuous sRGB `moncurve`, pure 2.2, ST 2084 on cd/m², and HLG through BT.2390's PQ → HLG
/// conversion at 1000 cd/m², each written out here and compared with the plan stages.
@Test func displayEncodings() throws {
    let gamma = 2.4, offset = 0.055
    let fs = (gamma - 1) / offset * pow(offset * gamma / ((gamma - 1) * (1 + offset)), gamma)
    let yb = pow(offset * gamma / ((gamma - 1) * (1 + offset)), gamma)
    let rs = pow((gamma - 1) / offset, gamma - 1) * pow((1 + offset) / gamma, gamma)
    func moncurveInverse(_ y: Double) -> Double { y >= yb ? (1 + offset) * pow(y, 1 / gamma) - offset : y * rs }
    func pqEncode(_ c: Double) -> Double {
        let lm = pow(c / 10000, 0.1593017578125)
        return pow((0.8359375 + 18.8515625 * lm) / (1 + 18.6875 * lm), 78.84375)
    }
    func hlg(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
        let yd = 0.2627 * rgb.x + 0.6780 * rgb.y + 0.0593 * rgb.z
        let scene = yd == 0 ? .zero : pow(yd / 1000, (1 - 1.2) / 1.2) * (rgb / 1000)
        let a = 0.17883277, b = 0.28466892, c = 0.55991073
        return SIMD3((0..<3).map { scene[$0] <= 1.0 / 12 ? (3 * scene[$0]).squareRoot() : a * log(12 * scene[$0] - b) + c })
    }
    #expect(close(fs * rs, 1, relative: 1e-14))
    let samples = (0...2000).map { (k: Int) -> SIMD3<Double> in
        let up = Double(k) / 2000, down = Double(2000 - k) / 2000
        return SIMD3<Double>(pow(up, 3), Double(k % 7) / 7, pow(down, 2))
    }
    let cases: [(ACESDisplayTransfer, Double, (SIMD3<Double>) -> SIMD3<Double>)] = [
        (.bt1886, 100, { SIMD3(pow($0.x / 100, 1 / 2.4), pow($0.y / 100, 1 / 2.4), pow($0.z / 100, 1 / 2.4)) }),
        (.gamma22, 100, { SIMD3(pow($0.x / 100, 1 / 2.2), pow($0.y / 100, 1 / 2.2), pow($0.z / 100, 1 / 2.2)) }),
        (.sRGBPiecewise, 100, { SIMD3(moncurveInverse($0.x / 100), moncurveInverse($0.y / 100), moncurveInverse($0.z / 100)) }),
        (.pq, 10000, { SIMD3(pqEncode($0.x), pqEncode($0.y), pqEncode($0.z)) }),
        (.hlg, 1000, hlg),
    ]
    for (transfer, scale, reference) in cases {
        let encoding = ACESDisplayEncoding(primaries: ACESOutputPreset.p3D65_1000nit_in_Rec2100D65_ST2084.encoding.primaries, transfer: transfer)
        let light = samples.map { $0 * scale }
        let signal = try onCPU(encoding.encodingStages, light)
        let decoded = try onCPU(encoding.decodingStages, signal)
        for i in light.indices {
            // The SDR stages scale by Float(0.01), 2e-8 relative.
            #expect(close(signal[i], reference(light[i]), relative: 1e-7, absolute: 1e-12), "\(transfer) \(light[i])")
            #expect(close(decoded[i], light[i], relative: 1e-6, absolute: 1e-9 * scale), "\(transfer) \(light[i])")
        }
    }
}

// MARK: - CPU reference

/// The stage is the rendering target's operations followed by the CTL's white limiting, white scaling,
/// encoding matrix and clamp, written out here from `ACESRenderingTarget`'s public API, in both directions.
@Test func composesRenderingTarget() throws {
    var random = Random(state: 7)
    for preset in ACESOutputPreset.allCases {
        let t = try ACESOutputTransform.preset(preset)
        let target = t.target
        let peak = t.peakLuminance / 100
        for aces in sceneColors() where Int(random.next() * 8) == 0 {
            let ap1 = simd_clamp(ap0ToAP1 * aces, SIMD3(repeating: 0), SIMD3(repeating: target.toneScale.forwardLimit))
            let jmh = target.compressGamut(target.toneMapAndCompressChroma(target.inputModel.jmh(fromRGB: ap1ToAP0 * ap1)))
            let limited = simd_clamp(target.limitingModel.rgb(fromJMh: jmh), .zero, SIMD3(repeating: peak)) * t.whiteScale
            let expected = simd_max(t.limitToDisplay * limited, .zero) * 100
            #expect(close(t.evaluate(aces), expected, relative: 1e-13, absolute: 1e-13 * t.peakLuminance), "\(preset) \(aces)")
        }
        for display in displayColors(t) where Int(random.next() * 8) == 0 {
            var limited = t.limitToDisplay.inverse * (display / 100)
            if t.scalesWhite { limited = simd_clamp(limited / t.whiteScale, .zero, SIMD3(repeating: 1)) }
            limited = simd_clamp(limited, .zero, SIMD3(repeating: peak))
            let jmh = target.decompressChromaAndInvertToneMap(target.decompressGamut(target.limitingModel.jmh(fromRGB: limited)))
            let expected = target.inputModel.rgb(fromJMh: jmh)
            #expect(close(t.reversed().evaluate(display), expected, relative: 1e-12, absolute: 1e-12), "\(preset) \(display)")
        }
    }
}

/// Neutral AP0 renders to the creative white at every exposure, nondecreasing; mid gray lands where the tone
/// scale puts it; the peak is reached exactly, as the CTL's clamp to the peak defines it.
@Test func neutralAxis() throws {
    for preset in ACESOutputPreset.allCases {
        let t = try ACESOutputTransform.preset(preset)
        let tone = t.target.toneScale
        // The creative white in encoding RGB, with its largest channel at 1 when white is scaled.
        let white = t.limitToDisplay * SIMD3(repeating: t.whiteScale)
        var previous = -1.0
        for k in 0...600 {
            let x = exp2(Double(k) / 20 - 16)
            let out = t.evaluate(SIMD3(repeating: x))
            let level = out.x / white.x
            #expect(close(out, white * level, relative: 1e-9, absolute: 1e-9 * t.peakLuminance), "\(preset) \(x)")
            #expect(level >= previous * (1 - 1e-12), "\(preset) \(x)")
            previous = level
        }
        // Mid gray: the tone scale's display luminance, which the JMh path reproduces through the input and
        // limiting models (both adapted to their own white).
        let gray = t.evaluate(SIMD3(repeating: ACESToneScale.sceneGray))
        #expect(close(gray.x / white.x, tone.luminance(scene: ACESToneScale.sceneGray), relative: 1e-9), "\(preset)")
        if preset.peakLuminance == 100 { #expect(abs(gray.x / white.x - 10.0) < 5e-4) }
        // The roof-hit value and everything above it reach the peak, clamped.
        for x in [tone.roofHit * 1.01, tone.forwardLimit, 1e6, 1e30] {
            #expect(close(t.evaluate(SIMD3(repeating: x)), white * t.peakLuminance, relative: 1e-12), "\(preset) \(x)")
        }
        #expect(t.evaluate(.zero) == .zero)
        #expect(t.reversed().evaluate(.zero) == .zero)
    }
}

/// Negative AP0 and AP0 outside AP1 render as the CTL renders them: AP1 is clamped to [0, forward limit]
/// first, so negative AP1 channels count as zero. Finite input gives finite output in `Double`, `Float` and
/// Metal, forward and inverse.
@Test func bounds() throws {
    let t = try ACESOutputTransform.preset(.p3D65_1000nit_in_Rec2100D65_ST2084)
    let negatives: [SIMD3<Double>] = [[-1, -1, -1], [-0.2, 0.5, 0.1], [0.3, -0.05, 0.6], [2, 1, -3], [-1e6, 0, 1]]
    for aces in negatives {
        let ap1 = simd_clamp(ap0ToAP1 * aces, .zero, SIMD3(repeating: t.target.toneScale.forwardLimit))
        #expect(close(t.evaluate(aces), t.evaluate(ap1ToAP0 * ap1), relative: 1e-12, absolute: 1e-12), "\(aces)")
    }
    #expect(t.evaluate(SIMD3(-1, -1, -1)) == .zero)
    let big = Double(Float.greatestFiniteMagnitude)
    let extremes: [SIMD3<Double>] = [
        [big, big, big], [-big, -big, -big], [big, -big, 0], [big, 0, -big], [0, big, 1], [1e30, -1e30, 1e-30],
        [1e-38, 1e-40, 0], [-0.0, 0, 0], [3e38, 1e-20, 2e-20], [1, 1, 3e38],
    ]
    for direction in [t, t.reversed()] {
        let gpu = try onDevice([.aces2Output(direction)], extremes)
        for (i, rgb) in extremes.enumerated() {
            let cpu = direction.evaluate(rgb)
            let float = direction.evaluateFloat(SIMD3<Float>(rgb))
            let finite = [cpu.x, cpu.y, cpu.z, gpu[i].x, gpu[i].y, gpu[i].z].allSatisfy { $0.isFinite }
            let floatFinite = float.x.isFinite && float.y.isFinite && float.z.isFinite
            #expect(finite && floatFinite, "\(direction.inverse) \(rgb)")
            if !direction.inverse { #expect(simd_reduce_max(cpu) <= t.peakLuminance * (1 + 1e-12) && simd_reduce_min(cpu) >= 0) }
        }
    }
}

// MARK: - Metal

/// Every preset, forward and inverse, on the device against the CPU `Double` reference, before and after the
/// display encoding.
@Test func cpuMatchesMetal() throws {
    let scenes = sceneColors()
    for preset in ACESOutputPreset.allCases {
        let t = try ACESOutputTransform.preset(preset)
        let peak = t.peakLuminance
        let stage = TransformStage.aces2Output(t)
        let gpu = try onDevice([stage], scenes)
        let cpu = scenes.map { t.evaluate($0) }
        let e = worstError(gpu, cpu, floor: 0.01 * peak)
        let floatError = worstError(gpu, scenes.map { SIMD3<Double>(t.evaluateFloat(SIMD3<Float>($0))) }, floor: 0.01 * peak)
        // Display-linear cd/m²: measured at most 1.9e-4 relative above 1% of peak (one small channel of a
        // saturated color) and 3.6e-6 of peak absolute below it, on every preset. The `Float` port, from the
        // same coefficients and equations, sits as far from Metal (1.9e-4, 2.9e-6 of peak): the difference is
        // Metal's fast functions, not the emitter.
        #expect(e.relative < 4e-4 && e.absolute < 1e-5 * peak, "\(preset): \(e)")
        #expect(floatError.relative < 4e-4 && floatError.absolute < 1e-5 * peak, "\(preset): \(floatError)")
        let encoded = [stage] + t.encoding.encodingStages
        let gpuSignal = try onDevice(encoded, scenes)
        let cpuSignal = try onCPU(encoded, scenes)
        let codes = zip(gpuSignal, cpuSignal).map { largestDifference($0, $1) * 4095 }
        // The display signal through the existing encoding stages: measured at most 0.30 of a 12-bit code
        // (a PQ channel near black on Rec.2020 1000 cd/m²), p99 at most 0.036.
        #expect(codes.max()! < 0.5 && percentile99(codes) < 0.05, "\(preset): \(codes.max()!)")
        if peak == 100 {
            let decode = t.encoding.decodingStages
            let deltas = try zip(onCPU(decode, gpuSignal), onCPU(decode, cpuSignal)).map { g, c in
                Colorimetry.deltaE2000(try lab(g / 100, t.encoding), try lab(c / 100, t.encoding))
            }
            // SDR: measured ΔE00 p99 at most 1.6e-4 and maximum 4.6e-4.
            #expect(percentile99(deltas) < 3e-4 && deltas.max()! < 1e-3, "\(preset)")
        }
        let inverse = t.reversed()
        let display = displayColors(t)
        let gpuScene = try onDevice([.aces2Output(inverse)], display)
        let cpuScene = display.map { inverse.evaluate($0) }
        let ei = worstError(gpuScene, cpuScene, floor: 0.01)
        // Inverse to AP0: measured at most 3.4e-3 relative above 0.01 (the inverse tone scale's slope near the
        // peak multiplies the `Float` error of the display value) and 1.5e-5 absolute below it.
        #expect(ei.relative < 6e-3 && ei.absolute < 3e-5, "\(preset): \(ei)")
    }
}

/// Display light inside the limiting gamut → inverse → forward returns to where it started, on the CPU and
/// on the device, wherever the inverse lands inside AP1. Where it lands outside AP1 (saturated colors at the
/// gamut's edge, mostly on wide-gamut HDR targets), the forward transform's AP1 clamp makes the round trip
/// lossy, as it is in the CTL.
@Test func roundTrip() throws {
    for preset in ACESOutputPreset.allCases {
        let t = try ACESOutputTransform.preset(preset)
        let inverse = t.reversed()
        let display = displayColors(t)
        let gpuScene = try onDevice([.aces2Output(inverse)], display)
        let gpuBack = try onDevice([.aces2Output(t)], gpuScene)
        var cpuInside = 0.0, gpuInside = 0.0, outside = 0.0, outsideCount = 0
        for (i, start) in display.enumerated() {
            let scene = inverse.evaluate(start)
            let cpu = largestDifference(t.evaluate(scene), start)
            let gpu = largestDifference(gpuBack[i], start)
            let ap1 = ap0ToAP1 * scene
            if simd_reduce_min(ap1) >= 0 && simd_reduce_max(ap1) <= t.target.toneScale.forwardLimit {
                cpuInside = max(cpuInside, cpu)
                gpuInside = max(gpuInside, gpu)
            } else {
                outside = max(outside, cpu)
                outsideCount += 1
            }
        }
        // Inside AP1: measured at most 1.15e-4 of peak on the CPU (0.011 cd/m² on P3 100 cd/m², at the gamut's
        // edge where the inverse's two-pass gamut decompression is approximate) and 1.16e-4 on the device.
        // Outside AP1: 0 of 3201 samples on SDR, 9 to 28 on P3-limited HDR and 126 to 200 on Rec.2020-limited
        // HDR, with errors up to 1.6e-2 of peak.
        #expect(cpuInside < 2e-4 * t.peakLuminance && gpuInside < 2e-4 * t.peakLuminance, "\(preset)")
        #expect(outsideCount <= (t.peakLuminance == 100 ? 0 : 250) && outside < 0.03 * t.peakLuminance, "\(preset)")
    }
}

/// The emitted source is the same for every preset in a direction: only the coefficients differ. It stays
/// bounded: one temporary per kernel operation and two bounded table searches.
@Test func emittedSource() throws {
    let presets = try ACESOutputPreset.allCases.map { try ACESOutputTransform.preset($0) }
    for inverse in [false, true] {
        let sources = try presets.map { try (inverse ? $0.reversed() : $0).metalStatements(base: 17) }
        for s in sources {
            #expect(s.source == sources[0].source)
            #expect(s.coefficients.count == 1953 && s.coefficients.allSatisfy(\.isFinite))
            // 15 202 bytes (528 lines) forward and 18 299 bytes (635 lines) inverse.
            #expect(s.source.utf8.count < 24_000)
            #expect(s.source.components(separatedBy: "for (").count - 1 == 2)
        }
    }
    let a = try presets[0].metalStatements(base: 0), b = try presets[5].metalStatements(base: 0)
    #expect(a.coefficients != b.coefficients)
}


// MARK: - Frozen fixtures

/// Inputs and outputs of `VideoBehaviorVersion.v1`, frozen: AP0 → display-linear cd/m² → display signal
/// (through `encoding.encodingStages`), and display-linear cd/m² → AP0. The HLG preset shares its stage with
/// P3-D65 1000 cd/m² PQ and differs in the signal; its inverse is frozen from the HLG signal.
private struct OutputFixture: Sendable {
    let preset: ACESOutputPreset
    let forward: [(aces: SIMD3<Double>, display: SIMD3<Double>, signal: SIMD3<Double>)]
    let inverse: [(display: SIMD3<Double>, aces: SIMD3<Double>)]
}

private let outputFixtures: [OutputFixture] = [
    OutputFixture(
        preset: .rec709D65_100nit_in_Rec709D65_BT1886,
        forward: [
            ([0.18, 0.18, 0.18], [9.9999325112602175, 9.9999325112602513, 9.9999325112602406], [0.38311760404399586, 0.38311760404399642, 0.3831176040439962]),
            ([1, 1, 1], [45.756579000767786, 45.756579000767807, 45.756579000767815], [0.72197524561734283, 0.72197524561734294, 0.72197524561734294]),
            ([0.02, 0.01, 0.005], [0.47341866723059833, 0.054395153896142842, 0.016925819144134463], [0.10748608308340932, 0.043633168384061997, 0.026826398355447145]),
            ([0.9, 0.2, 0.05], [98.231536907371847, 5.4560385667276456, 2.9446639993391295], [0.99259302834193319, 0.29764522912751257, 0.2301962390246555]),
            ([0.05, 0.3, 0.6], [6.7802502842452704e-16, 17.584307410059843, 26.189470590430979], [7.0202468225722792e-08, 0.48469535462843799, 0.57220651164128056]),
            ([4, 0.5, 0.2], [99.999999999999972, 23.029761720522735, 21.968397878803376], [0.99999999068677403, 0.54235951600914434, 0.53180121265650182]),
            ([0.3, -0.05, 0.6], [25.145944946155396, 1.6696951661326043e-16, 32.162158363012395], [0.56259384881938101, 3.9153040329169708e-08, 0.62334310045116603]),
            ([20, 22, 25], [95.270182390809765, 95.998252102797011, 96.33707548186473], [0.98001354426576204, 0.98312720716182911, 0.9845715225642121]),
        ],
        inverse: [
            ([10, 10, 10], [0.18000102318955108, 0.18000102318955113, 0.18000102318955108]),
            ([50, 20, 5], [0.53889860452043836, 0.36001717009395073, 0.10915069696797557]),
            ([5, 40, 80], [0.6089527822576043, 0.83216505750340453, 1.7595637461068279]),
            ([90, 85, 3], [2.8981332682440906, 3.0579023000920591, 0.14201827849427939]),
            ([0.5, 0.2, 0.1], [0.02116690495769534, 0.01670855976293829, 0.011619273872508109]),
        ]),
    OutputFixture(
        preset: .p3D65_1000nit_in_Rec2100D65_ST2084,
        forward: [
            ([0.18, 0.18, 0.18], [14.511552007246371, 14.511552007246392, 14.511552007246381], [0.32983706941132568, 0.32983706941132568, 0.32983706941132568]),
            ([1, 1, 1], [106.56389194964979, 106.56389194964974, 106.56389194964984], [0.51447259116102795, 0.51447259116103705, 0.51447259116102795]),
            ([0.02, 0.01, 0.005], [0.42326872805709809, 0.10640129520749367, 0.033530751394478073], [0.11048139205924221, 0.063988750735058844, 0.038459359777303699]),
            ([0.9, 0.2, 0.05], [127.57330808167298, 17.334445880493174, 5.4198790303683211], [0.53271423299010656, 0.34476023743777456, 0.25358682776947589]),
            ([0.05, 0.3, 0.6], [7.0915173933390339, 24.599586815677057, 42.12646543425754], [0.27328215720672405, 0.37511672176641947, 0.42411919037102624]),
            ([4, 0.5, 0.2], [562.57573645112382, 44.463000559590917, 30.29990120426454], [0.68932332184543443, 0.42918346634732618, 0.39377633642486337]),
            ([0.3, -0.05, 0.6], [25.823846321489512, 2.0180753644440315, 46.21242185231484], [0.37942708607178749, 0.18874237564512655, 0.43281955332361949]),
            ([20, 22, 25], [752.49229075275798, 765.96448879112108, 777.54624714130159], [0.72086787402682062, 0.7227969750744353, 0.7244287976955095]),
        ],
        inverse: [
            ([100, 100, 100], [0.93975589459904718, 0.93975589459904707, 0.93975589459904696]),
            ([500, 200, 50], [4.147860146869462, 1.8052086081053769, 0.24610044139323584]),
            ([50, 400, 800], [2.964775513526849, 5.4270517713609649, 12.263219007771452]),
            ([900, 850, 30], [17.992027688968079, 18.202386144205597, 0.14788575414937388]),
            ([5, 2, 1], [0.074102659810225596, 0.047539700332087202, 0.030748208405313577]),
        ]),
    OutputFixture(
        preset: .rec2100D65_1000nit_in_Rec2100D65_ST2084,
        forward: [
            ([0.18, 0.18, 0.18], [14.511552007246362, 14.51155200724639, 14.511552007246378], [0.32983706941132568, 0.32983706941132568, 0.32983706941132568]),
            ([1, 1, 1], [106.56389194964973, 106.56389194964974, 106.56389194964979], [0.51447259116103705, 0.51447259116103705, 0.51447259116102795]),
            ([0.02, 0.01, 0.005], [0.42326872805709792, 0.10640129520749365, 0.033530751394478059], [0.11048139205924221, 0.063988750735058844, 0.038459359777303699]),
            ([0.9, 0.2, 0.05], [127.57330808167291, 17.334445880493181, 5.4198790303683184], [0.532714232990116, 0.34476023743777456, 0.25358682776947589]),
            ([0.05, 0.3, 0.6], [2.5741516220171756e-15, 24.938859909664508, 52.287794546025204], [1.0123564382131759e-06, 0.37632998072468804, 0.44454311695685506]),
            ([4, 0.5, 0.2], [574.52375562378609, 41.83632085362126, 28.777366369856384], [0.69159698081355192, 0.4234726605600499, 0.38912119086106317]),
            ([0.3, -0.05, 0.6], [26.176890688596483, 0, 48.963392235669758], [0.3806363365565909, 7.3095590257839665e-07, 0.43829186706559109]),
            ([20, 22, 25], [752.49229075275764, 765.96448879112154, 777.54624714130159], [0.72086787402682062, 0.7227969750744353, 0.7244287976955095]),
        ],
        inverse: [
            ([100, 100, 100], [0.93975589459904718, 0.93975589459904707, 0.93975589459904696]),
            ([500, 200, 50], [4.1478601468694691, 1.8052086081053775, 0.24610044139323584]),
            ([50, 400, 800], [2.5136245174302019, 4.9111274051602294, 9.6432300847625623]),
            ([900, 850, 30], [17.985825284772456, 18.197574706837582, 0.15155005115740905]),
            ([5, 2, 1], [0.074102659810225541, 0.047539700332087216, 0.030748208405313577]),
        ]),
    OutputFixture(
        preset: .p3D65_1000nit_in_Rec2100D65_HLG,
        forward: [
            ([0.18, 0.18, 0.18], [14.511552007246371, 14.511552007246392, 14.511552007246381], [0.29689854557974454, 0.29689854557974477, 0.29689854557974465]),
            ([1, 1, 1], [106.56389194964979, 106.56389194964974, 106.56389194964984], [0.64086475418139055, 0.64086475418139033, 0.64086475418139066]),
            ([0.02, 0.01, 0.005], [0.42326872805709809, 0.10640129520749367, 0.033530751394478073], [0.072924753653246577, 0.036562874894259377, 0.020525253138919529]),
            ([0.9, 0.2, 0.05], [127.57330808167298, 17.334445880493174, 5.4198790303683211], [0.70703867713809276, 0.29497032933399975, 0.16493702166494348]),
            ([0.05, 0.3, 0.6], [7.0915173933390339, 24.599586815677057, 42.12646543425754], [0.20122278598186571, 0.3747757463423243, 0.49043909491448057]),
            ([4, 0.5, 0.2], [562.57573645112382, 44.463000559590917, 30.29990120426454], [0.94682185038568889, 0.42138075069405279, 0.34785312958195891]),
            ([0.3, -0.05, 0.6], [25.823846321489512, 2.0180753644440315, 46.21242185231484], [0.40564258464968916, 0.11339705281146523, 0.53970594149608719]),
            ([20, 22, 25], [752.49229075275798, 765.96448879112108, 777.54624714130159], [0.95602547570949037, 0.95929658277135621, 0.96206163372223175]),
        ],
        inverse: [
            ([100, 100, 100], [0.93975589459904718, 0.93975589459904707, 0.93975589459904696]),
            ([500, 200, 50], [4.147860146869462, 1.8052086081053769, 0.24610044139323584]),
            ([50, 400, 800], [2.964775513526849, 5.4270517713609649, 12.263219007771452]),
            ([900, 850, 30], [17.992027688968079, 18.202386144205597, 0.14788575414937388]),
            ([5, 2, 1], [0.074102659810225596, 0.047539700332087202, 0.030748208405313577]),
        ]),
]

private func fixtureClose(_ actual: SIMD3<Double>, _ expected: SIMD3<Double>) -> Bool {
    (0..<3).allSatisfy { abs(actual[$0] - expected[$0]) <= 1e-12 * max(1, abs(expected[$0])) }
}

@Test func frozenOutputFixtures() throws {
    // The tables come from bisections with fixed tolerances and the per-sample math is closed form, so the
    // numbers are deterministic; budget 1e-12 relative above 1, absolute below.
    for fixture in outputFixtures {
        let t = try ACESOutputTransform.preset(fixture.preset)
        let inverse = t.reversed()
        for (aces, display, signal) in fixture.forward {
            let out = t.evaluate(aces)
            #expect(fixtureClose(out, display), "\(fixture.preset) \(aces): \(out)")
            let encoded = try onCPU([.aces2Output(t)] + t.encoding.encodingStages, [aces])[0]
            #expect(fixtureClose(encoded, signal), "\(fixture.preset) \(aces): \(encoded)")
        }
        for (display, aces) in fixture.inverse {
            #expect(fixtureClose(inverse.evaluate(display), aces), "\(fixture.preset) \(display)")
        }
        if fixture.preset.encoding.transfer == .hlg {
            for (display, aces) in fixture.inverse {
                let signal = try onCPU(t.encoding.encodingStages, [display])[0]
                let decoded = try onCPU(t.encoding.decodingStages + [.aces2Output(inverse)], [signal])[0]
                // The HLG signal round trip adds about 1e-15 relative before the inverse.
                #expect(close(decoded, aces, relative: 1e-11, absolute: 1e-12), "\(fixture.preset) \(display)")
            }
        }
    }
}

// MARK: - Academy reference images

/// A decoded image's RGB, read from the file's own samples without color matching.
private func readImage(_ url: URL) -> (width: Int, height: Int, pixels: [SIMD3<Double>])? {
    let options = [kCGImageSourceShouldAllowFloat: true] as CFDictionary
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
        let image = CGImageSourceCreateImageAtIndex(source, 0, options), let data = image.dataProvider?.data
    else { return nil }
    let bits = image.bitsPerComponent
    let channels = image.bitsPerPixel / max(bits, 1)
    let info = image.bitmapInfo
    let isFloat = info.contains(.floatComponents)
    let order = CGBitmapInfo(rawValue: info.rawValue & CGBitmapInfo.byteOrderMask.rawValue)
    let little = order == .byteOrder16Little || order == .byteOrder32Little
    let alpha = image.alphaInfo
    let first = alpha == .first || alpha == .premultipliedFirst || alpha == .noneSkipFirst ? 1 : 0
    guard channels >= 3 + first, [8, 16, 32].contains(bits), let bytes = CFDataGetBytePtr(data),
        image.bytesPerRow * image.height <= CFDataGetLength(data)
    else { return nil }
    func component(_ offset: Int) -> Double {
        switch bits {
        case 8: return Double(bytes[offset]) / 255
        case 16:
            let a = UInt16(bytes[offset]), b = UInt16(bytes[offset + 1])
            let raw = little ? a | b << 8 : a << 8 | b
            return isFloat ? Double(Float16(bitPattern: raw)) : Double(raw) / 65535
        default:
            let v = (0..<4).map { UInt32(bytes[offset + $0]) }
            let raw = little ? v[0] | v[1] << 8 | v[2] << 16 | v[3] << 24 : v[0] << 24 | v[1] << 16 | v[2] << 8 | v[3]
            return isFloat ? Double(Float(bitPattern: raw)) : Double(raw) / Double(UInt32.max)
        }
    }
    let step = bits / 8
    var pixels = [SIMD3<Double>]()
    pixels.reserveCapacity(image.width * image.height)
    for y in 0..<image.height {
        for x in 0..<image.width {
            let base = y * image.bytesPerRow + x * channels * step + first * step
            pixels.append(SIMD3(component(base), component(base + step), component(base + 2 * step)))
        }
    }
    return (image.width, image.height, pixels)
}

/// Compares every preset with the Academy's reference renders for the pinned release when they are
/// under `Local/` (any folder): an ACES input `<image>.exr` (from `01 ACES/`) beside
/// `<image>_Output.Academy.<preset>.tiff` (from `02 Output_on_ACES/d65` or `d60`). They are references only
/// (docs/development.md rule 1) and are never committed. Without them the test reports what it looked for and passes.
@Test func academyReferenceImages() throws {
    let root = URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    let local = root.appending(path: "Local")
    let files = (FileManager.default.enumerator(at: local, includingPropertiesForKeys: nil)?.allObjects ?? [])
        .compactMap { $0 as? URL }
    let inputs = files.filter { $0.pathExtension.lowercased() == "exr" && !$0.lastPathComponent.contains("Output.Academy.") }
    var compared = 0
    for preset in ACESOutputPreset.allCases {
        let suffix = "_Output.Academy.\(preset.rawValue)"
        for output in files where ["tif", "tiff"].contains(output.pathExtension.lowercased())
            && output.deletingPathExtension().lastPathComponent.hasSuffix(suffix)
        {
            let stem = String(output.deletingPathExtension().lastPathComponent.dropLast(suffix.count))
            guard let input = inputs.first(where: { $0.deletingPathExtension().lastPathComponent == stem }) else { continue }
            let source = try #require(readImage(input), "Cannot read \(input.path)")
            let expected = try #require(readImage(output), "Cannot read \(output.path)")
            try #require(source.width == expected.width && source.height == expected.height)
            let t = try ACESOutputTransform.preset(preset)
            let indices = Array(stride(from: 0, to: source.pixels.count, by: 7))
            let signal = try onCPU([.aces2Output(t)] + t.encoding.encodingStages, indices.map { source.pixels[$0] })
            let codes = zip(indices, signal).map { i, s in largestDifference(s, expected.pixels[i]) * 1023 }
            print("ACES 2.0 reference \(output.lastPathComponent): \(indices.count) pixels, 10-bit code difference max \(codes.max() ?? 0), p99 \(percentile99(codes))")
            #expect(percentile99(codes) < 1, "\(output.lastPathComponent)")
            compared += 1
        }
    }
    if compared == 0 {
        print(
            "Skipping ACES 2.0 reference images: none under \(local.path). Expected the Academy's reference renders for "
                + "aces-output \(ACES2.presetCommit.prefix(7)): an input such as '01 ACES/SonyF35.StillLife.exr' and outputs such "
                + "as '02 Output_on_ACES/d65/SonyF35.StillLife_Output.Academy.Rec709-D65_100nit_in_Rec709-D65_BT1886.tiff', "
                + "anywhere under Local/.")
    }
}

