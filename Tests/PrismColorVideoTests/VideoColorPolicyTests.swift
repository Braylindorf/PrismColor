import CoreGraphics
import CoreVideo
import Foundation
import Metal
import PrismColorCore
import PrismColorMetal
import PrismColorVideo
import Testing
import simd

@Suite struct VideoColorPolicyTests {
    // Capture: macOS 27.2.1 (26B131), arm64. CVImageBufferCreateColorSpaceFromAttachments
    // with BT.709 primaries/transfer/matrix → CGColor.converted, relative colorimetric, nil options.
    private static let capture = "macOS 27.2.1 (26B131), CoreVideo 1-1-1 → CoreGraphics relative colorimetric"
    private static let anchors: [(code: Float, bt1886: Double, apple: Double)] = [
        (0, 0, 0),
        (1.0 / 16, 0.001288581944114155, 0.004353073425590992),
        (0.5, 0.18946457081379978, 0.25686147809028625),
        (0.75, 0.5013569413029385, 0.5688567757606506),
        (1, 1, 1),
    ]

    @Test func bt1886IsDefaultAndMatchesAnnexOne() throws {
        let plan = try Rec709DisplayPolicy.previewPlan()
        let signal = Self.anchors.map { SIMD3(repeating: $0.code) }
        let output = try run(plan, signal)
        #expect(try run(Rec709DisplayPolicy.previewPlan(behavior: .v1), signal) == output)
        // BT.1886 Annex 1 with zero black and normalized white. Below 0.001 relative light,
        // use 1e-8 absolute for Float rounding. Above the floor allow 2e-6 relative for Metal pow.
        for (actual, anchor) in zip(output, Self.anchors) {
            for channel in 0..<3 {
                let expected = anchor.bt1886
                #expect(abs(Double(actual[channel]) - expected) <= max(1e-8, expected * 2e-6))
            }
        }
    }

    @Test func frozenCurveAndViewingDifference() throws {
        let source = try appleSource()
        let linear = try #require(CGColorSpace(name: CGColorSpace.extendedLinearSRGB))
        let apple = try Rec709DisplayPolicy.previewPlan(policy: .applePlayback)
        let bt1886 = try Rec709DisplayPolicy.previewPlan()
        let codes = (0...1024).map { SIMD3(repeating: Float($0) / 1024) }
        let frozen = try run(apple, codes)
        let live = try codes.map { try convert($0, from: source, to: linear) }
        let knotErrors = zip(frozen, live).map { Colorimetry.deltaE2000(neutralLab($0.x), neutralLab($1.x)) }
        // At the exact knots there is no interpolation error. Allow Float rounding through CoreGraphics and Metal.
        expectDeltaE(knotErrors, p99: 0.00002, maximum: 0.00005, context: Self.capture)

        let signals = Self.anchors.map { SIMD3(repeating: $0.code) }
        let appleAnchors = try run(apple, signals)
        let btAnchors = try run(bt1886, signals)
        let errors = zip(zip(appleAnchors, btAnchors), Self.anchors).map { outputs, fixture in
            let actual = Colorimetry.deltaE2000(neutralLab(outputs.0.x), neutralLab(outputs.1.x))
            let expected = Colorimetry.deltaE2000(neutralLab(fixture.apple), neutralLab(fixture.bt1886))
            return abs(actual - expected)
        }
        expectDeltaE(errors, p99: 0.0001, maximum: 0.0001, context: Self.capture)
        #expect(appleAnchors[1].x > btAnchors[1].x)
        #expect(appleAnchors[2].x > btAnchors[2].x)
    }

    @Test(arguments: [CGColorSpace.sRGB as String, CGColorSpace.displayP3 as String])
    func displayPlansMatchLiveCoreGraphics(name: String) throws {
        let display = try #require(CGColorSpace(name: name as CFString))
        let source = try appleSource()
        let linear = try #require(CGColorSpace(name: CGColorSpace.extendedLinearSRGB))
        let lab = try #require(CGColorSpace(name: CGColorSpace.genericLab))
        let input = ramp() + patches()
        for policy in [Rec709DisplayPolicy.applePlayback, .bt1886] {
            let plan = try Rec709DisplayPolicy.previewPlan(policy: policy, to: display)
            let output = try run(plan, input)
            let errors = try zip(input, output).map { signal, actual in
                let expected: SIMD3<Double>
                if policy == .applePlayback {
                    expected = try convert(signal, from: source, to: display)
                } else {
                    // BT.1886 Annex 1 defines relative display light V^2.4 when black is zero.
                    let light = SIMD3(pow(Double(signal.x), 2.4), pow(Double(signal.y), 2.4), pow(Double(signal.z), 2.4))
                    expected = try convert(light, from: linear, to: display)
                }
                return try displayError(actual, expected, in: display, lab: lab)
            }
            // Subvisual budgets accommodate interpolation near the measured toe and the platform CMM's Float precision.
            expectDeltaE(errors, p99: 0.002, maximum: 0.015, context: "\(Self.capture), \(name), \(policy)")
        }
    }

    @Test func callerSuppliedRGBDisplayProfile() throws {
        let name = CGColorSpace.adobeRGB1998
        let display = try #require(CGColorSpace(name: name))
        let source = try appleSource()
        let lab = try #require(CGColorSpace(name: CGColorSpace.genericLab))
        let input = ramp() + patches()
        let output = try run(Rec709DisplayPolicy.previewPlan(policy: .applePlayback, to: display), input)
        let errors = try zip(input, output).map { signal, actual in
            let expected = try convert(signal, from: source, to: display)
            return try displayError(actual, expected, in: display, lab: lab)
        }
        // The 65^3 table interpolates across display channel toes and quantizes each vertex to UInt16.
        if #available(macOS 27, *) {
            expectDeltaE(errors, p99: 0.10, maximum: 0.20, context: name as String)
        } else {
            // ColorSync and CoreGraphics evaluate this profile's gamma curve differently near black.
            expectDeltaE(errors, p99: 0.50, maximum: 1.15, context: name as String)
        }
        #expect(throws: ColorError.self) {
            try Rec709DisplayPolicy.previewPlan(to: CGColorSpaceCreateDeviceGray())
        }
    }

    @Test func exactExportTags() throws {
        let standard = try Rec709ExportTagging.bt709.export()
        let explicit = try Rec709ExportTagging.explicitGamma.export(range: .full, chromaLocation: .center)
        let compensated = try Rec709ExportTagging.measuredCompensation.export()
        let descriptions = [standard.signal, explicit.signal, compensated.signal]
        #expect(descriptions.map { $0.primaries.rawValue } == [1, 1, 1])
        #expect(descriptions.map { $0.transfer.rawValue } == [1, 2, 1])
        #expect(descriptions.map { $0.matrix.rawValue } == [1, 1, 1])
        #expect(descriptions.map(\.gammaLevel) == [nil, 2.4, nil])
        #expect(descriptions.map(\.range) == [.narrow, .full, .narrow])
        #expect(descriptions.map(\.chromaLocation) == [nil, .center, nil])
        #expect(standard.pixelPlan == nil)
        #expect(explicit.pixelPlan == nil)
        #expect(compensated.pixelPlan?.inputs == 3)
        #expect(compensated.pixelPlan?.outputs == 3)
        #expect(try Rec709ExportTagging.bt709.export(behavior: .v1).signal == standard.signal)
        #expect(try Rec709ExportTagging.explicitGamma.export(range: .full, chromaLocation: .center, behavior: .v1).signal
                == explicit.signal)
    }

    @Test func compensationRoundTripsThroughLiveAppleColorMatch() throws {
        let source = try appleSource()
        let linear = try #require(CGColorSpace(name: CGColorSpace.extendedLinearSRGB))
        let neutralRamp = ramp()
        let original = neutralRamp + patches()
        let export = try Rec709ExportTagging.measuredCompensation.export(behavior: .v1)
        let plan = try #require(export.pixelPlan)
        let compensated = try run(plan, original)
        #expect(compensated.first == .zero)
        #expect(compensated[neutralRamp.count - 1] == .one)
        let light = try compensated.map { try convert($0, from: source, to: linear) }
        let errors = zip(original, light).flatMap { signal, rgb in
            // Express the light after Apple playback back in the starting BT.1886 code domain.
            (0..<3).map { abs(Double(signal[$0]) - pow(max(0, rgb[$0]), 1 / 2.4)) }
        }
        // One quarter of a normalized full-range 10-bit code allows measured interpolation near the toe.
        let maximum = errors.max() ?? .infinity
        #expect(maximum * 1023 <= 0.25, "Round trip maximum (10-bit codes): \(maximum * 1023)")
    }

    private func ramp() -> [SIMD3<Float>] {
        (0...4095).map { SIMD3(repeating: Float($0) / 4095) }
    }

    private func patches() -> [SIMD3<Float>] {
        // Unit primaries and secondaries plus off-axis levels, including colors near black.
        let corners: [SIMD3<Float>] = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 0]]
        let levels: [Float] = [0.013, 0.057, 0.143, 0.367, 0.529, 0.743, 0.931]
        return corners + levels.flatMap { r in levels.flatMap { g in levels.map { b in SIMD3(r, g, b) } } }
    }

    private func appleSource() throws -> CGColorSpace {
        let tags = [
            kCVImageBufferColorPrimariesKey: kCVImageBufferColorPrimaries_ITU_R_709_2,
            kCVImageBufferTransferFunctionKey: kCVImageBufferTransferFunction_ITU_R_709_2,
            kCVImageBufferYCbCrMatrixKey: kCVImageBufferYCbCrMatrix_ITU_R_709_2,
        ] as CFDictionary
        return try #require(CVImageBufferCreateColorSpaceFromAttachments(tags)?.takeRetainedValue())
    }

    private func convert<T: BinaryFloatingPoint>(
        _ rgb: SIMD3<T>, from source: CGColorSpace, to destination: CGColorSpace
    ) throws -> SIMD3<Double> {
        let color = try #require(CGColor(colorSpace: source, components: [CGFloat(rgb.x), CGFloat(rgb.y), CGFloat(rgb.z), 1]))
        let components = try #require(color.converted(to: destination, intent: .relativeColorimetric, options: nil)?.components)
        try #require(components.count == 4)
        return SIMD3(Double(components[0]), Double(components[1]), Double(components[2]))
    }

    private func neutralLab<T: BinaryFloatingPoint>(_ light: T) -> Lab {
        Colorimetry.lab(Colorimetry.d50 * Double(light))
    }

    private func displayError(
        _ actual: SIMD3<Float>, _ expected: SIMD3<Double>, in display: CGColorSpace, lab: CGColorSpace
    ) throws -> Double {
        let a = try convert(actual, from: display, to: lab)
        let b = try convert(expected, from: display, to: lab)
        return Colorimetry.deltaE2000(a, b)
    }

    private func expectDeltaE(_ errors: [Double], p99: Double, maximum: Double, context: String) {
        let sorted = errors.sorted()
        let percentile = sorted[Int(Double(sorted.count - 1) * 0.99)]
        let peak = sorted.last ?? .infinity
        #expect(percentile <= p99, "\(context), ΔE00 p99 \(percentile)")
        #expect(peak <= maximum, "\(context), ΔE00 maximum \(peak)")
    }

    private func run(_ plan: TransformPlan, _ rgb: [SIMD3<Float>]) throws -> [SIMD3<Float>] {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let resources = try MetalResources(MetalProgram(plan), device: device)
        let input = rgb.map { SIMD4($0, 0.25) }
        let length = input.count * MemoryLayout<SIMD4<Float>>.stride
        let source = try #require(device.makeBuffer(bytes: input, length: length))
        let destination = try #require(device.makeBuffer(length: length))
        let command = try #require(device.makeCommandQueue()?.makeCommandBuffer())
        let encoder = try #require(command.makeComputeCommandEncoder())
        encoder.setComputePipelineState(resources.samples)
        resources.bindTables(to: encoder)
        encoder.setBuffer(source, offset: 0, index: 1)
        encoder.setBuffer(destination, offset: 0, index: 2)
        encoder.dispatchThreads(.init(width: input.count, height: 1, depth: 1),
                                threadsPerThreadgroup: .init(width: resources.samples.threadExecutionWidth, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        try #require(command.status == .completed)
        let result = UnsafeBufferPointer(
            start: destination.contents().assumingMemoryBound(to: SIMD4<Float>.self), count: input.count)
        return result.map { SIMD3($0.x, $0.y, $0.z) }
    }
}
