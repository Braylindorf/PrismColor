import ICCFixtures
@preconcurrency import ColorSync
import CoreGraphics
import Foundation
import Metal
import PrismColorApple
import PrismColorCore
import PrismColorMetal
import Testing
import simd

@Test(arguments: [255, 65535]) func genericDisplay(maxCode: Int) throws {
    let press = try AppleProfile.colorSyncNamed(kColorSyncGenericCMYKProfile.takeUnretainedValue())
    try validateDisplay(press, maxCode: maxCode)
}

@Test(arguments: [false, true]) func pressDisplay(wide: Bool) throws {
    let press = try AppleProfile(PressFixture.profile(wide: wide))
    try validateDisplay(press, maxCode: 65535)
    try validateDisplay(press, maxCode: 65535, owned: true)
    try validateOwnedStages([press])
}

private func validateDisplay(_ press: AppleProfile, maxCode: Int, owned: Bool = false) throws {
    let p3 = try AppleProfile.colorSyncNamed(kColorSyncDisplayP3Profile.takeUnretainedValue())
    let options = owned ? ConversionOptions(blackPoint: .iso18619, policy: .prismV1)
        : ConversionOptions(blackPoint: .colorSyncOption)
    let cpu = try ColorConversion.make(from: press, to: p3, options: options)
    let inspection = cpu.inspectPlan(linearDisplayP3: true)
    guard case .recognized(let plan) = inspection else { throw ColorError("Unrecognized display plan: \(inspection)") }
    let program = try MetalProgram(plan)
    let device = try #require(MTLCreateSystemDefaultDevice())
    let gpu = try MetalResources(program, device: device)
    let side = 256
    let count = side * side
    var seed: UInt32 = 330
    var input = [SIMD4<Float>](repeating: .zero, count: count)
    for i in 0..<count {
        for channel in 0..<4 {
            seed = seed &* 1_664_525 &+ 1_013_904_223
            let u = Double(seed >> 16) / 65535
            let x: Double =
                switch i / 8192 {
                case 4: channel == (i / 2048) % 4 ? u : 0
                case 5: 0.75 + 0.25 * u
                case 6: abs(((i >> channel) & 1 == 0 ? 0 : 1) - 0.002 * u)
                case 7: Double((i >> (channel * 3)) & 7) / 7
                default: u
                }
            input[i][channel] = Float((x * Double(maxCode)).rounded()) / Float(maxCode)
        }
    }
    let region = MTLRegionMake2D(0, 0, side, side)
    func texture(_ format: MTLPixelFormat) throws -> any MTLTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: format, width: side, height: side, mipmapped: false)
        d.storageMode = .shared
        d.usage = [.shaderRead, .shaderWrite]
        return try #require(device.makeTexture(descriptor: d))
    }
    let ink = try texture(.rgba32Float)
    let alpha = try texture(.r32Float)
    let output = try texture(.rgba16Float)
    let coverage = (0..<count).map { owned ? Float($0 % 5) / 4 : 1 }
    zip(input, coverage).map { $0 * $1 }.withUnsafeBytes {
        ink.replace(region: region, mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: side * 16)
    }
    coverage.withUnsafeBytes {
        alpha.replace(region: region, mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: side * 4)
    }
    let command = try #require(device.makeCommandQueue()?.makeCommandBuffer())
    let encoder = try #require(command.makeComputeCommandEncoder())
    encoder.setComputePipelineState(gpu.display)
    gpu.bindTables(to: encoder)
    encoder.setTexture(ink, index: 0)
    encoder.setTexture(alpha, index: 1)
    encoder.setTexture(output, index: 3)
    encoder.dispatchThreads(
        .init(width: side, height: side, depth: 1), threadsPerThreadgroup: .init(width: 8, height: 8, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    #expect(command.status == .completed)
    var result = [SIMD4<Float16>](repeating: .zero, count: count)
    result.withUnsafeMutableBytes {
        output.getBytes($0.baseAddress!, bytesPerRow: side * 8, from: region, mipmapLevel: 0)
    }
    if owned { #expect(zip(result, coverage).allSatisfy { Float($0.w) == $1 }) }
    let oracle = owned ? try ICCConversion(from: press.profile, to: p3.profile, intent: options.intent,
        policy: .prismV1, compensateBlack: true) : nil
    let rgb = owned ? [] : try cpu.convert(input.flatMap { [$0.x, $0.y, $0.z, $0.w] })
    // Same rounded D50 adaptation and reference illuminant as Chroma's render gate.
    func lab(_ v: XYZ) -> Lab {
        let white = XYZ(0.96422, 1, 0.82521)
        let xyz = XYZ(
            dot(v, [0.515102, 0.291965, 0.157153]), dot(v, [0.241182, 0.692236, 0.066582]),
            dot(v, [-0.001049, 0.041881, 0.784378]))
        return Colorimetry.lab(xyz / white * Colorimetry.d50)
    }
    let errors = try (0..<count).map { i in
        func linear(_ c: Int) -> Double { TransferFunction.sRGB.decode(Double(rgb[3 * i + c])) }
        let v = result[i]
        let expected: XYZ
        if let oracle {
            expected = try oracle.linearRGB(SIMD4<Double>(input[i])) * Double(coverage[i])
        } else {
            expected = [linear(0), linear(1), linear(2)]
        }
        return Colorimetry.deltaE2000(lab([Double(v.x), Double(v.y), Double(v.z)]), lab(expected))
    }
    for start in [0, count / 2] {
        let sorted = errors[start..<start + count / 2].sorted()
        let p99 = sorted[Int(Double(sorted.count) * 0.99)]
        let maximum = try #require(sorted.last)
        print(owned ? "Owned RGBA16F display" : "Metal", press.name, maxCode, start == 0 ? "random" : "structured", "ΔE00 p99", p99, "max", maximum)
        guard p99 <= (owned ? 0.07 : 0.5), maximum <= (owned ? 0.12 : 1), sorted.allSatisfy(\.isFinite) else {
            throw ColorError("CMYK display exceeds ΔE00 limits.")
        }
    }
}

@Test func associatedOwnedDisplay() throws {
    let press = try AppleProfile.colorSyncNamed(kColorSyncGenericCMYKProfile.takeUnretainedValue())
    let gray = try AppleProfile(ICCWriter.gray(GrayEncoding(transfer: .gamma(1)), description: "Linear Gray", copyright: ""))
    for source in [press, gray, try AppleProfile.named(CGColorSpace.adobeRGB1998)] {
        try validateDisplay(source, maxCode: 65535, owned: true)
    }
}

@Test func ownedDisplayAgreesWithLinearReference() throws {
    let gray = try AppleProfile(ICCWriter.gray(GrayEncoding(transfer: .gamma(2.2)), description: "Gray", copyright: ""))
    let press = try AppleProfile.colorSyncNamed(kColorSyncGenericCMYKProfile.takeUnretainedValue())
    let rgb = try AppleProfile.named(CGColorSpace.adobeRGB1998)
    let linear = try AppleProfile(ICCWriter.gray(white: .d65, curve: .identity, description: "Linear", copyright: ""))
    try validateOwnedStages([press, gray, rgb, linear], linearDigest: linear.digest)
}

@Suite struct LinkedDisplayTests {
    @Test(arguments: [BlackPointMode.off, .colorSyncOption])
    func genericGrayAgreesWithLinearReference(blackPoint: BlackPointMode) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let gray = try AppleProfile.colorSyncNamed(kColorSyncGenericGrayProfile.takeUnretainedValue())
        let p3 = try AppleProfile.colorSyncNamed(kColorSyncDisplayP3Profile.takeUnretainedValue())
        let conversion = try ColorConversion.make(from: gray, to: p3, options: .init(blackPoint: blackPoint))
        let plan = try #require(conversion.inspectPlan(linearDisplayP3: true).plan)
        #expect(plan.inputs == 1 && plan.outputs == 3)
        let levels = (0...1024).map { Float($0) / 1024 } + [-0.25, 1.25]
        let input = levels.map { SIMD4<Float>($0, 7, 8, 9) }
        let resources = try MetalResources(MetalProgram(plan), device: device)
        let actual = try evaluate(input, resources: resources, device: device, queue: queue)
        var maximum = 0.0
        for (sample, output) in zip(input, actual) {
            let reference = try conversion.linearDisplayP3(SIMD4<Double>(sample))
            for c in 0..<3 {
                let error = abs(Double(output[c]) - reference[c])
                #expect(error < 1e-6)
                maximum = max(maximum, error)
            }
            if sample.x == 0.5 {
                #expect(abs(reference.x - 0.287174623) < 1e-6)
                print("Generic Gray", blackPoint, "at 0.5, CPU", reference, "Metal", output)
            }
        }
        print("Generic Gray", blackPoint, "maximum absolute error", maximum)
    }
}

private func validateOwnedStages(_ profiles: [AppleProfile], linearDigest: String? = nil) throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let queue = try #require(device.makeCommandQueue())
    let p3 = try AppleProfile.colorSyncNamed(kColorSyncDisplayP3Profile.takeUnretainedValue())
    var patches: [SIMD4<Float>] = [.zero, .one, [0,1,0,0], [-0.125,0,0,0], [2,0,0,0]]
    var state: UInt32 = 83
    for i in 0..<32768 {
        var sample = SIMD4<Float>.zero
        for c in 0..<4 {
            state = state &* 1664525 &+ 1013904223
            sample[c] = i < 16384 ? Float(state >> 8) / 16777215 : Float((i >> (3*c)) & 7) / 7
        }
        patches.append(sample)
    }
    let columns = p3.profile.colorants
    let matrix = try simd_double3x3(columns: (#require(columns["rXYZ"]), #require(columns["gXYZ"]), #require(columns["bXYZ"])))
    for source in profiles {
        for compensate in [false, true] {
            let options = ConversionOptions(blackPoint: compensate ? .iso18619 : .off, policy: .prismV1)
            let cpu = try ICCConversion(from: source.profile, to: p3.profile, intent: options.intent,
                                        policy: .prismV1, compensateBlack: compensate)
            let conversion = try ColorConversion.make(from: source, to: p3, options: options)
            let plan = try #require(conversion.inspectPlan(linearDisplayP3: true).plan)
            let result = try evaluate(patches, resources: MetalResources(MetalProgram(plan), device: device), device: device, queue: queue)
            var errors = [Double]()
            for (s, r) in zip(patches, result) {
                let expected = try cpu.linearRGB(SIMD4<Double>(s))
                let actual = XYZ(Double(r.x), Double(r.y), Double(r.z))
                errors.append(Colorimetry.deltaE2000(Colorimetry.lab(matrix * expected), Colorimetry.lab(matrix * actual)))
            }
            if source.colorModel == .cmyk { #expect(result[0].x == 1 && result[0].y == 1 && result[0].z == 1) }
            if source.digest == linearDigest {
                #expect(result[3].x < 0 && result[4].x > 1)
            }
            errors.sort()
            let p99 = errors[errors.count * 99 / 100], peak = try #require(errors.last)
            print("Owned display", source.name, compensate, "p99", p99, "max", peak)
            #expect(errors.allSatisfy(\.isFinite) && p99 < 0.001 && peak < 0.005)
        }
    }
}

@Test func softProofGridAndLayout() throws {
    let table = try SoftProofTable(
        gridSize: 3,
        separate: { (rgb: [Float]) -> [Float] in
            stride(from: 0, to: rgb.count, by: 3).flatMap { (i: Int) -> [Float] in
                [rgb[i], rgb[i + 1], rgb[i + 2], 0.0001]
            }
        },
        preview: { (inks: [Float]) -> [Float] in
            stride(from: 0, to: inks.count, by: 4).flatMap { (i: Int) -> [Float] in
                [inks[i] + inks[i + 3], inks[i + 1], inks[i + 2]]
            }
        })
    #expect(table.bytesPerRow == 24 && table.bytesPerImage == 72)
    #expect(table.rgba16[4..<8].elementsEqual([32768, 0, 0, 65535]))
    let color = table.lookup(r: 0.25, g: 0.5, b: 1)
    #expect(color.r == 16384.0 / 65535 && color.g == 32768.0 / 65535 && color.b == 1)
}

@Test func ownedCurvesOnDevice() throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let queue = try #require(device.makeCommandQueue())
    var maximum: Float = 0
    let curves: [TransferFunction] = [.gamma(2.2), .sRGB, .bt709, .bt2020TwelveBit, .pq, .hlg, .vLog]
    for curve in curves {
        let stages: [TransformStage] = [
            .transfer(channel: 0, function: curve, encoding: false),
            .transfer(channel: 1, function: curve, encoding: true),
        ]
        let resources = try MetalResources(MetalProgram(TransformPlan(inputs: 3, stages: stages)), device: device)
        let linear = (1...128).map { Float($0) / 128 * (curve == .pq ? 10000 : 1) }
        let codes = (1...128).map { Float($0) / 128 }
        let input = zip(codes, linear).map { SIMD4<Float>($0, $1, 0, 0) }
        let result = try evaluate(input, resources: resources, device: device, queue: queue)
        for (i, (decoded, encoded)) in zip(curve.decode(codes), curve.encode(linear)).enumerated() {
            maximum = max(maximum, abs(result[i].x - decoded) / (curve == .pq ? 10000 : 1), abs(result[i].y - encoded))
        }
    }
    print("Owned Metal/Float CPU channel maximum", maximum)
    #expect(maximum < 0.0001)
}

private func evaluate(
    _ input: [SIMD4<Float>], resources: MetalResources, device: any MTLDevice,
    queue: any MTLCommandQueue
) throws -> [SIMD4<Float>] {
    let buffer = try #require(device.makeBuffer(bytes: input, length: input.count * 16))
    let output = try #require(device.makeBuffer(length: input.count * 16))
    let command = try #require(queue.makeCommandBuffer())
    let encoder = try #require(command.makeComputeCommandEncoder())
    encoder.setComputePipelineState(resources.samples)
    encoder.setBuffer(buffer, offset: 0, index: 1)
    encoder.setBuffer(output, offset: 0, index: 2)
    resources.bindTables(to: encoder)
    encoder.dispatchThreads(
        .init(width: input.count, height: 1, depth: 1), threadsPerThreadgroup: .init(width: 32, height: 1, depth: 1)
    )
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    #expect(command.status == .completed)
    let result = output.contents().assumingMemoryBound(to: SIMD4<Float>.self)
    return Array(UnsafeBufferPointer(start: result, count: input.count))
}

@Test func composedOwnedPlanAndHLGOnDevice() throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let queue = try #require(device.makeCommandQueue())
    let src = try RGBEncoding(
        red: .init(0.64, 0.33), green: .init(0.3, 0.6), blue: .init(0.15, 0.06),
        tone: GrayEncoding(transfer: .sRGB, range: 16...235))
    let dst = try GrayEncoding(transfer: .gamma(2.2))
    let conversion = try EncodingConversion(from: .rgb(src), to: .gray(dst))
    let plan = try conversion.transformPlan()
    let program = try MetalProgram(plan)
    let input: [SIMD4<Float>] = [[16, 16, 16, 0], [60, 109, 200, 0], [235, 16, 16, 0]]
    let actual = try evaluate(input, resources: MetalResources(program, device: device), device: device, queue: queue)
    let expected = try conversion.convert(input.flatMap { [$0.x, $0.y, $0.z] })
    let maxGray = zip(actual, expected).map { abs($0.x - $1) }.max() ?? 0
    print("Owned RGB-to-gray plan maximum", maxGray)
    #expect(maxGray < 1e-6)

    let scene: [SIMD4<Float>] = [.zero, [0.4, 0.08, 0.1, 0], [1, 1, 1, 0]]
    for inverse in [false, true] {
        let plan = try TransformPlan(inputs: 3, stages: [.hlgDisplay(peak: 1000, gamma: 1.2, inverse: inverse)])
        let samples = scene.map { inverse ? $0 * 1000 : $0 }
        let result = try evaluate(
            samples, resources: MetalResources(MetalProgram(plan), device: device), device: device, queue: queue)
        var maximum = 0.0
        for (v, r) in zip(samples, result) {
            let rgb = XYZ(Double(v.x), Double(v.y), Double(v.z))
            let expected =
                inverse
                ? HLGDisplay.scene(rgb, peak: 1000, gamma: 1.2) : HLGDisplay.display(rgb, peak: 1000, gamma: 1.2)
            maximum = max(
                maximum, abs(XYZ(Double(r.x), Double(r.y), Double(r.z)) - expected).max() / (inverse ? 1 : 1000))
        }
        print("HLG GPU normalized OOTF maximum", inverse, maximum)
        #expect(maximum < 1e-6)
    }
}

@Test func multiFunctionDevicePlans() throws {
    let press = try AppleProfile(MultiFunctionFixture.press())
    let rgb = try AppleProfile.named(CGColorSpace.sRGB)
    let device = try #require(MTLCreateSystemDefaultDevice())
    let queue = try #require(device.makeCommandQueue())
    for (a,b) in [(press,rgb), (rgb,press)] {
        let cpu = try ICCConversion(from: a.profile, to: b.profile, intent: .relativeColorimetric, paperWhite: .zeroInk)
        let transform = try ColorConversion.make(from: a, to: b, options: .init(policy: .specification, paperWhite: .zeroInk))
        let plan = try #require(transform.inspectPlan().plan)
        let inputs: [SIMD4<Float>] = [.zero, .one, [0.3, 0.4, 0.8, 0.15]]
        let result = try evaluate(inputs, resources: MetalResources(MetalProgram(plan), device: device),
                                  device: device, queue: queue)
        for (x,y) in zip(inputs,result) {
            let ref = cpu.convert(SIMD4<Double>(x))
            for c in 0..<b.channelCount { #expect(abs(Double(y[c])-ref[c]) < 0.00002) }
        }
    }
}

@Test func labAndTransferPlansOnDevice() throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let queue = try #require(device.makeCommandQueue())
    func run(_ plan: TransformPlan, _ samples: [SIMD4<Float>]) throws -> [SIMD4<Float>] {
        try evaluate(samples, resources: MetalResources(MetalProgram(plan), device: device), device: device, queue: queue)
    }
    let rgb = try AppleProfile.named(CGColorSpace.sRGB)
    let gray = try AppleProfile.named(CGColorSpace.genericGrayGamma2_2)
    let press = try AppleProfile.colorSyncNamed(kColorSyncGenericCMYKProfile.takeUnretainedValue())
    let samples: [SIMD4<Float>] = [.zero, .one, [0.17, 0.1, 0.31, 0.7], [0.75, 0.5, 0.25, 0]]
    let options = ConversionOptions(blackPoint: .iso18619, policy: .specification)
    for profile in [rgb, gray, press] {
        let forward = try LabConversion(profile: profile, direction: .deviceToLab, options: options)
        let reverse = try LabConversion(profile: profile, direction: .labToDevice, options: options)
        let lab = try run(#require(forward.inspectPlan().plan), samples)
        let deviceValues = try run(#require(reverse.inspectPlan().plan), lab)
        for i in samples.indices {
            let expected = try forward.convert(SIMD4<Double>(samples[i]))
            let actual = lab[i]
            #expect(Colorimetry.deltaE2000(Lab(expected.x, expected.y, expected.z),
                                          Lab(Double(actual.x), Double(actual.y), Double(actual.z))) < 0.004)
            let separated = try reverse.convert(SIMD4<Double>(actual))
            for c in 0..<profile.channelCount {
                #expect(abs(separated[c] - Double(deviceValues[i][c])) < 0.0003)
            }
        }
    }

    let curve = ToneCurve.parametric(try .init(type: 4, parameters: [2, 1, 0, 0.5, 0.5, 0.125, 0.05]))
    let external = try ICCWriter.gray(white: .d65, curve: curve, description: "Extended ordinate", copyright: "")
    for icc in [rgb.profile, gray.profile, external] {
        let transfer = try ProfileTransferCurves.resolve(icc).get()
        let input = (0...1024).map { i in SIMD4<Float>(repeating: Float(i) / 1024) }
        let linear = try run(transfer.plan(.decode), input)
        let roundTrip = try run(transfer.plan(.encode), linear)
        for i in input.indices {
            for c in 0..<transfer.channels {
                let expected = try transfer.decode(Double(input[i][c]), channel: c)
                #expect(abs(expected - Double(linear[i][c])) < 0.00001)
                #expect(abs(roundTrip[i][c] - input[i][c]) < 0.00004)
            }
        }
    }
}

@Test func softProofAllowsUnsnappedInk() throws {
    func separate(_ rgb: [Float]) -> [Float] {
        let ink: [Float] = [0.0004, 0.9996, 0.5, 0]
        return (0..<rgb.count / 3).flatMap { _ in ink }
    }
    func preview(_ inks: [Float]) -> [Float] {
        stride(from: 0, to: inks.count, by: 4).flatMap { (i: Int) -> [Float] in [inks[i], inks[i + 1], inks[i + 2]] }
    }
    let defaultTable = try SoftProofTable(gridSize: 2, separate: separate, preview: preview)
    let unboundedTable = try SoftProofTable(gridSize: 2, inkSnap: .none, separate: separate, preview: preview)
    #expect(defaultTable.rgba16.prefix(4).elementsEqual([0, 65535, 32768, 65535]))
    #expect(unboundedTable.rgba16.prefix(4).elementsEqual([26, 65509, 32768, 65535]))
}
