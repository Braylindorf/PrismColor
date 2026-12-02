import Darwin
import Foundation
import Metal
import PrismColorCore
import PrismColorMetal
import Testing

@Suite(.serialized)
struct LightLevelKernelsTests {
    private typealias CPU = LightLevelAnalysis

    @Test(arguments: [MTLPixelFormat.rgba16Float, .rgba32Float])
    func syntheticFrames(format: MTLPixelFormat) async throws {
        let gpu = try await LightLevelGPU()
        let rect = MTLRegionMake2D(2, 1, 7, 5)
        let count = rect.size.width * rect.size.height
        var highlight = [SIMD3<Float>](repeating: .zero, count: count)
        highlight[count - 1] = [1_000, 2_000, 3_000]
        let field = [SIMD3<Float>](repeating: .init(repeating: 203), count: count)
        let mixed: [SIMD3<Float>] = [
            [17, 2, 0], [0, 400, 12], [5, 4, 600], [200, 100, 0], [-40, .nan, 100],
            [-0.0, -.infinity, .infinity], [20_000, 0, 0], [0, 200_000, 0], [10_000, 10_000, 10_000]
        ]
        let pq: [SIMD3<Float>] = [[0.5, 0.25, 0.75], [-0.25, .infinity, .nan], [0.001, 0.125, 0.45], [0.7, 0, 0.1]]
        let clampedPQ = pq + [[1.25, 1, 1.5]]
        let fixtures: [([SIMD3<Float>], CPU.Input)] = [
            (highlight, .displayLinear), (field, .displayLinear), (mixed, .displayLinear), (pq, .pq), (clampedPQ, .pq)
        ]
        var cpuClip = CPU.ClipAccumulator()
        var gpuClip = LightLevelKernels.ClipAccumulator()
        #expect(gpuClip.contentLightLevel == cpuClip.contentLightLevel)
        for (values, input) in fixtures {
            let active = (0..<count).map { values[$0 % values.count] }
            let (frame, samples) = try gpu.upload(active, rect: rect, format: format)
            let expected = try CPU.analyzeFrame(samples, width: rect.size.width, height: rect.size.height, input: input)
            let actual = try await gpu.analyze(frame, rect: rect, input: input)
            expectAgreement(actual, expected, count: count, input: input)
            cpuClip.append(expected)
            gpuClip.append(actual)
            #expect(gpuClip.contentLightLevel == cpuClip.contentLightLevel)
        }
    }

    @Test(arguments: [CPU.Input.displayLinear, .pq])
    func boundaryBins(input: LightLevelAnalysis.Input) async throws {
        let gpu = try await LightLevelGPU()
        let edges = (1...CPU.histogramBinCount).flatMap { edge -> [SIMD3<Float>] in
            let y = Float(edge) * Float(CPU.histogramPeakLuminance) / Float(CPU.histogramBinCount)
            if input == .pq {
                let code = Float(TransferFunction.pq.encode(Double(y)))
                return [SIMD3(repeating: code.nextDown), SIMD3(repeating: code), SIMD3(repeating: code.nextUp)]
            }
            let red = Float(Double(y) / ZoneMasks.rec2020Luminance.x)
            return [SIMD3(repeating: y.nextDown), SIMD3(repeating: y), SIMD3(repeating: y.nextUp),
                    SIMD3(red.nextDown, 0, 0), SIMD3(red, 0, 0), SIMD3(red.nextUp, 0, 0)]
        }
        let rect = MTLRegionMake2D(1, 2, 256, edges.count / 256)
        let (frame, samples) = try gpu.upload(edges, rect: rect, format: .rgba32Float)
        let expected = try CPU.analyzeFrame(samples, width: rect.size.width, height: rect.size.height, input: input)
        expectAgreement(try await gpu.analyze(frame, rect: rect, input: input), expected, count: samples.count, input: input)
    }

    @Test func pqHalfSubnormalCodes() async throws {
        let gpu = try await LightLevelGPU()
        let rect = MTLRegionMake2D(0, 0, 32, 32)
        let pixels = (UInt16(0)..<1024).map { SIMD3<Float>(repeating: Float(Float16(bitPattern: $0))) }
        let (frame, samples) = try gpu.upload(pixels, rect: rect, format: .rgba16Float)
        let expected = try CPU.analyzeFrame(samples, width: rect.size.width, height: rect.size.height, input: .pq)
        expectAgreement(try await gpu.analyze(frame, rect: rect, input: .pq), expected, count: samples.count, input: .pq)
    }

    @Test func referenceReadbackFromPrivateTexture() async throws {
        let gpu = try await LightLevelGPU()
        let rect = MTLRegionMake2D(3, 2, 257, 133)
        let count = rect.size.width * rect.size.height
        var rounding = [SIMD3<Float>](repeating: [203, 0, 0], count: count)
        rounding[count - 1].x = Float(203).nextUp
        let fullBinCut = [SIMD3<Float>](repeating: .init(repeating: 9.765625), count: count)
        for (index, values) in [rounding, fullBinCut].enumerated() {
            let (source, samples) = try gpu.upload(values, rect: rect, format: .rgba32Float)
            let frame = try gpu.makePrivateCopy(source)
            let expected = try CPU.analyzeFrame(samples, width: rect.size.width, height: rect.size.height)
            let actual = try await gpu.analyze(frame, rect: rect)
            expectAgreement(actual, expected, count: count)
            if index == 0 {
                #expect(actual.contentLightLevel.maxFrameAverageLightLevel == 204)
            }
        }
    }

    @Test func tinyAndLargeLinearValues() async throws {
        let gpu = try await LightLevelGPU()
        let rect = MTLRegionMake2D(0, 0, 2, 2)
        let tiny = Float.leastNonzeroMagnitude
        let large = Float.greatestFiniteMagnitude
        let cases: [[SIMD3<Float>]] = [
            [[tiny, 0, 0], .zero, [0, tiny * 2, 0], [0, 0, tiny]],
            [[large, 0, 0], [0, large, 0], [0, 0, large], .zero]
        ]
        for pixels in cases {
            let (frame, samples) = try gpu.upload(pixels, rect: rect, format: .rgba32Float)
            let expected = try CPU.analyzeFrame(samples, width: rect.size.width, height: rect.size.height)
            expectAgreement(try await gpu.analyze(frame, rect: rect), expected, count: samples.count)
        }
        let pq = Float(7.309559e-7)
        let (frame, samples) = try gpu.upload([[pq, 0, 0], [pq.nextUp, 0, 0], [pq * 1.01, 0, 0], .zero],
                                              rect: rect, format: .rgba32Float)
        let expected = try CPU.analyzeFrame(samples, width: 2, height: 2, input: .pq)
        expectAgreement(try await gpu.analyze(frame, rect: rect, input: .pq), expected, count: samples.count, input: .pq)
    }

    @Test(arguments: [CPU.Input.displayLinear, .pq])
    func randomFourK(input: LightLevelAnalysis.Input) async throws {
        let gpu = try await LightLevelGPU()
        let width = 3840, height = 2160
        let rect = MTLRegionMake2D(0, 0, width, height)
        var random = LightLevelRandom()
        let values = (0..<(width * height)).map { _ -> SIMD3<Float> in
            let rgb = SIMD3(random.unit(), random.unit(), random.unit())
            if input == .pq { return rgb * 1.03 - 0.025 }
            return rgb * 14_000 - 250
        }
        let format: MTLPixelFormat = input == .pq ? .rgba32Float : .rgba16Float
        let (frame, samples) = try gpu.upload(values, rect: rect, format: format)
        let expected = try CPU.analyzeFrame(samples, width: width, height: height, input: input)
        let actual = try await gpu.analyze(frame, rect: rect, input: input)
        expectAgreement(actual, expected, count: samples.count, input: input)
        print("4K \(input) agreement | peak and histogram equality \(actual.maxLightLevel == expected.maxLightLevel && actual.luminanceHistogram == expected.luminanceHistogram)"
              + " | mean relative error \(abs(actual.averageLightLevel / expected.averageLightLevel - 1))")
    }

    @Test func invalidInput() async throws {
        let gpu = try await LightLevelGPU()
        let rect = MTLRegionMake2D(0, 0, 3, 3)
        let good = try gpu.texture(.rgba32Float, width: 3, height: 3)
        let badFormat = try gpu.texture(.bgra8Unorm, width: 3, height: 3)
        let writeOnly = try gpu.texture(.rgba16Float, width: 3, height: 3, usage: .shaderWrite)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: 3, height: 3, mipmapped: false)
        descriptor.swizzle = MTLTextureSwizzleChannels(red: .blue, green: .green, blue: .red, alpha: .alpha)
        let swizzled = try #require(gpu.device.makeTexture(descriptor: descriptor))
        let command = try #require(gpu.queue.makeCommandBuffer())
        let encoder = try #require(command.makeComputeCommandEncoder())
        defer { encoder.endEncoding() }
        for frame in [badFormat, writeOnly, swizzled] {
            #expect(throws: ColorError.self) { try gpu.kernels.encode(frame: frame, activeRect: rect, to: encoder) }
        }
        for badRect in [
            MTLRegionMake2D(-1, 0, 3, 3), MTLRegionMake2D(0, 0, 0, 3), MTLRegionMake2D(0, 0, 3, -1),
            MTLRegionMake2D(1, 1, 3, 3), MTLRegionMake3D(0, 0, 1, 3, 3, 1), MTLRegionMake3D(0, 0, 0, 3, 3, 2),
            MTLRegionMake2D(0, 0, Int.max, 3), MTLRegionMake2D(Int.max, 0, 1, 3)
        ] {
            #expect(throws: ColorError.self) { try gpu.kernels.encode(frame: good, activeRect: badRect, to: encoder) }
        }
        let readback = try gpu.kernels.encode(frame: good, activeRect: rect, to: encoder)
        await #expect(throws: ColorError.self) { try await readback.read(after: command) }
    }

    #if !DEBUG
    @Test func fourKTiming() async throws {
        let gpu = try await LightLevelGPU()
        let width = 3840, height = 2160
        let rect = MTLRegionMake2D(0, 0, width, height)
        let frame = try gpu.texture(.rgba16Float, width: width, height: height)
        print("4K RGBA16F light levels | \(hardwareModel()) | \(gpu.device.name) | \(ProcessInfo.processInfo.operatingSystemVersionString)")
        for input in [CPU.Input.displayLinear, .pq] {
            let scale: Float16 = input == .pq ? 1 : 10_000
            var random = LightLevelRandom()
            let pixels = (0..<(width * height)).map { i -> SIMD4<Float16> in
                if i < width * height / 2 { return [scale / 4, scale / 8, scale / 2, 1] }
                return [Float16(random.unit()) * scale, Float16(random.unit()) * scale, Float16(random.unit()) * scale, 1]
            }
            gpu.replace(frame, with: pixels)
            func run() throws -> Double {
                let (command, _) = try gpu.encode(frame, rect: rect, input: input)
                return (command.gpuEndTime - command.gpuStartTime) * 1000
            }
            for _ in 0..<8 { _ = try run() }
            let times = try (0..<32).map { _ in try run() }.sorted()
            let mean = times.reduce(0, +) / Double(times.count)
            let p95 = times[Int(ceil(Double(times.count) * 0.95)) - 1]
            print("4K \(input) light levels | mean \(mean) ms | p95 \(p95) ms | 8 warm-up, \(times.count) measured")
            #expect(times[0] > 0)
            #expect(p95 < 16, "4K light-level p95 frame budget")
        }
    }
    #endif

    private func expectAgreement(
        _ actual: LightLevelKernels.FrameStatistics, _ expected: CPU.FrameStatistics,
        count: Int, input: CPU.Input = .displayLinear
    ) {
        #expect(actual.maxLightLevel == expected.maxLightLevel)
        #expect(actual.luminanceHistogram == expected.luminanceHistogram)
        let budget = input == .pq ? LightLevelKernels.pqAverageRelativeBudget : LightLevelKernels.displayLinearAverageRelativeBudget
        #expect(abs(actual.averageLightLevel - expected.averageLightLevel) <= expected.averageLightLevel * budget)
        #expect(abs(actual.sumLightLevel - expected.averageLightLevel * Double(count)) <= expected.averageLightLevel * Double(count) * budget)
        var clip = CPU.ClipAccumulator()
        clip.append(expected)
        #expect(actual.contentLightLevel == clip.contentLightLevel)
    }
}

private struct LightLevelGPU {
    let device: any MTLDevice
    let queue: any MTLCommandQueue
    let kernels: LightLevelKernels

    init() async throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        self.device = device
        queue = try #require(device.makeCommandQueue())
        kernels = try await LightLevelKernels.load(device: device)
    }

    func texture(
        _ format: MTLPixelFormat, width: Int, height: Int, usage: MTLTextureUsage = .shaderRead,
        storage: MTLStorageMode = .shared
    ) throws -> any MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
        descriptor.usage = usage
        descriptor.storageMode = storage
        return try #require(device.makeTexture(descriptor: descriptor))
    }

    func upload(
        _ values: [SIMD3<Float>], rect: MTLRegion, format: MTLPixelFormat
    ) throws -> (any MTLTexture, [SIMD3<Float>]) {
        let width = rect.size.width + rect.origin.x * 2
        let height = rect.size.height + rect.origin.y * 2
        let frame = try texture(format, width: width, height: height)
        func padded<Scalar: BinaryFloatingPoint & SIMDScalar>(as: Scalar.Type) -> [SIMD4<Scalar>] {
            var pixels = [SIMD4<Scalar>](repeating: SIMD4(65_504, 65_504, 65_504, .infinity), count: width * height)
            for y in 0..<rect.size.height {
                for x in 0..<rect.size.width {
                    let rgb = values[y * rect.size.width + x]
                    pixels[(rect.origin.y + y) * width + rect.origin.x + x] =
                        SIMD4(Scalar(rgb.x), Scalar(rgb.y), Scalar(rgb.z), .nan)
                }
            }
            return pixels
        }
        if format == .rgba16Float {
            replace(frame, with: padded(as: Float16.self))
            return (frame, values.map { SIMD3<Float>(SIMD3<Float16>($0)) })
        }
        replace(frame, with: padded(as: Float.self))
        return (frame, values)
    }

    func replace<T>(_ frame: any MTLTexture, with pixels: [T]) {
        pixels.withUnsafeBufferPointer {
            if let address = $0.baseAddress {
                frame.replace(region: MTLRegionMake2D(0, 0, frame.width, frame.height), mipmapLevel: 0,
                              withBytes: address, bytesPerRow: frame.width * MemoryLayout<T>.stride)
            }
        }
    }

    func makePrivateCopy(_ frame: any MTLTexture) throws -> any MTLTexture {
        let output = try texture(frame.pixelFormat, width: frame.width, height: frame.height, storage: .private)
        let command = try #require(queue.makeCommandBuffer())
        let blit = try #require(command.makeBlitCommandEncoder())
        blit.copy(from: frame, to: output)
        blit.endEncoding()
        try complete(command)
        return output
    }

    func encode(
        _ frame: any MTLTexture, rect: MTLRegion, input: LightLevelAnalysis.Input
    ) throws -> (any MTLCommandBuffer, LightLevelKernels.Readback) {
        let command = try #require(queue.makeCommandBuffer())
        let encoder = try #require(command.makeComputeCommandEncoder())
        let readback: LightLevelKernels.Readback
        do { readback = try kernels.encode(frame: frame, activeRect: rect, input: input, to: encoder) }
        catch {
            encoder.endEncoding()
            throw error
        }
        encoder.endEncoding()
        try complete(command)
        return (command, readback)
    }

    func analyze(
        _ frame: any MTLTexture, rect: MTLRegion, input: LightLevelAnalysis.Input = .displayLinear
    ) async throws -> LightLevelKernels.FrameStatistics {
        let (command, readback) = try encode(frame, rect: rect, input: input)
        return try await readback.read(after: command)
    }

    private func complete(_ command: any MTLCommandBuffer) throws {
        command.commit()
        command.waitUntilCompleted()
        if let error = command.error { throw error }
        try #require(command.status == .completed)
    }
}

private struct LightLevelRandom {
    private var state: UInt64 = 0xA1A0_5C25_355A_EF1B

    mutating func unit() -> Float {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return Float(state >> 40) / 16_777_216
    }
}

#if !DEBUG
private func hardwareModel() -> String {
    var length = 0
    guard sysctlbyname("hw.model", nil, &length, nil, 0) == 0, length > 0 else { return "model unavailable" }
    var data = [CChar](repeating: 0, count: length)
    guard sysctlbyname("hw.model", &data, &length, nil, 0) == 0, length <= data.count else { return "model unavailable" }
    return String(decoding: data.prefix { $0 != 0 }.map(UInt8.init(bitPattern:)), as: UTF8.self)
}
#endif
