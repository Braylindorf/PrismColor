import CryptoKit
import Darwin
import Foundation
import Metal
import PrismColorCore
import PrismColorMetal
import Testing
import simd

@Suite(.serialized)
struct VideoScopeKernelsTests {
    private typealias Scope = VideoScopes
    private typealias GPUScopes = VideoScopeKernels

    @Test(arguments: [CICPMatrixCoefficients.bt709, .bt2020NonConstant], VideoScopes.BarLevel.allCases)
    func colorBars(matrix: CICPMatrixCoefficients, level: VideoScopes.BarLevel) async throws {
        let gpu = try await ScopeGPU()
        let width = 64, height = 13
        let bars = Scope.ColorBar.allCases.map { $0.rgb(level: level) }
        let pixels = (0..<(width * height)).map { bars[($0 % width) / (width / bars.count)] }
        let transform = try YCbCr(matrix: matrix)
        let yCbCr = pixels.map { transform.encode($0) }
        for (input, data) in [(GPUScopes.SignalLayout.rgb, pixels), (.yCbCr, yCbCr)] {
            let uploaded = try gpu.upload(data, width: width, height: height, format: .rgba16Float)
            for scope in try fixtures(matrix: matrix, input: input, size: 257) {
                let reference = scope.bins(for: uploaded.samples, width: width)
                let actual = try gpu.histogram(scope.gpu, frame: uploaded.texture)
                #expect(actual == counts(reference, size: actual.count), "\(scope.name) \(matrix) \(level) \(input)")
            }
        }
    }

    @Test func denseAgreement() async throws {
        let gpu = try await ScopeGPU()
        let probe = try gpu.makeBinProbe()
        let width = 517, height = 521
        var random = ScopeRandom()
        for input in [GPUScopes.SignalLayout.rgb, .yCbCr] {
            let pixels = (0..<(width * height)).map { _ -> SIMD3<Double> in
                switch input {
                case .rgb: return SIMD3(random.unit(), random.unit(), random.unit()) * 1.25 - 0.125
                case .yCbCr: return SIMD3(random.unit() * 1.25 - 0.125, random.unit() * 1.10 - 0.55,
                                           random.unit() * 1.10 - 0.55)
                }
            }
            let uploaded = try gpu.upload(pixels, width: width, height: height, format: .rgba32Float)
            for scope in try fixtures(matrix: .bt2020NonConstant, input: input, size: 513, gain: 1.25) {
                let reference = scope.bins(for: uploaded.samples, width: width)
                let actual = try gpu.bins(scope.gpu, frame: uploaded.texture, probe: probe)
                let histogram = try gpu.histogram(scope.gpu, frame: uploaded.texture)
                #expect(histogram == counts(actual, size: histogram.count), "\(scope.name) \(input) exact integer accumulation")

                var changedPixels = 0, changedBins = 0, changedViewport = 0, maximumDistance = 0
                let rasterWidth = scope.gpu.raster.width
                for (a, r) in zip(actual, reference) where a != r {
                    changedPixels += 1
                    for lane in 0..<3 where a[lane] != r[lane] {
                        changedBins += 1
                        if a[lane] == noBin || r[lane] == noBin {
                            changedViewport += 1
                        } else {
                            let dx = abs(Int(a[lane]) % rasterWidth - Int(r[lane]) % rasterWidth)
                            let dy = abs(Int(a[lane]) / rasterWidth - Int(r[lane]) / rasterWidth)
                            maximumDistance = max(maximumDistance, max(dx, dy))
                        }
                    }
                }
                print("\(scope.name) \(input): \(changedPixels)/\(reference.count) pixels, "
                      + "\(changedBins) bin changes (\(changedViewport) viewport), max \(maximumDistance) bins on either axis")
                // The PQ Float EOTF cancels near peak light. The other mappings only round
                // matrix, division and raster arithmetic. A boundary move may cross one bin.
                let pq = scope.name.contains("PQ")
                #expect(changedPixels <= (pq ? 3000 : 40), "\(scope.name) \(input)")
                #expect(changedViewport <= 4, "\(scope.name) \(input)")
                #expect(maximumDistance <= 1, "\(scope.name) \(input)")
            }
        }
    }

    @Test func scopeEndpointsAndReuse() async throws {
        let gpu = try await ScopeGPU()
        let probe = try gpu.makeBinProbe()
        let values: [SIMD3<Double>] = [
            [0, 0.5, 0.5], [0, -0.5, -0.5], [0, 0.5, -0.5], [0, -0.5, 0.5], [0, 0, 0],
            [0, 0.51, 0], [1, 0, 0], [-0.125, 0, 0], [1.125, 0, 0],
            [0.508078421517399, 0, 0], [0.5806888810416109, 0, 0], [0.751827096247041, 0, 0],
            [.infinity, 0, 0], [0, .nan, 0], [0, 0, -.infinity]
        ]
        let frame = try gpu.upload(values, width: values.count, height: 1, format: .rgba32Float)
        let raster = try Scope.Raster(width: 15, height: 17)
        let histogram = try GPUScopes.Histogram.waveform(
            raster: raster, layout: .luma, limits: -12.5...112.5, matrix: .bt709, input: .yCbCr)
        let reference = try Scope.Waveform(raster: raster, layout: .luma, limits: -12.5...112.5, matrix: .bt709)
        let cases = try fixtures(matrix: .bt709, input: .yCbCr, size: 17)
            + [ScopeFixture(name: "Custom limits", gpu: histogram, reference: .waveform(reference, .yCbCr))]
        for scope in cases {
            let expected = scope.bins(for: frame.samples, width: values.count)
            #expect(try gpu.bins(scope.gpu, frame: frame.texture, probe: probe) == expected, "\(scope.name)")
        }

        let chartPixels: [SIMD3<Double>] = [.zero, [-1, -1, -1], [1, 1, 1], [.nan, 0, 0],
                                            SIMD3(repeating: Double(Float.greatestFiniteMagnitude))]
        let chartFrame = try gpu.upload(chartPixels, width: chartPixels.count, height: 1, format: .rgba32Float)
        let encoding = try testEncoding(.bt709)
        for diagram in Scope.ChromaticityChart.Diagram.allCases {
            let chart = try GPUScopes.Histogram.chromaticity(raster: raster, diagram: diagram, encoding: encoding)
            let reference = Scope.ChromaticityChart(raster: raster, diagram: diagram, encoding: encoding)
            let expected = ScopeFixture(name: "Chart", gpu: chart, reference: .chromaticity(reference))
                .bins(for: chartFrame.samples, width: chartPixels.count)
            #expect(try gpu.bins(chart, frame: chartFrame.texture, probe: probe) == expected)
        }

        let buffer = try gpu.scopes.makeHistogramBuffer(for: histogram, frame: frame.texture, storageMode: .shared)
        let one = try gpu.histogram(histogram, frame: frame.texture, reusing: buffer)
        #expect(one.reduce(0, +) > 0)
        _ = try gpu.encode { try gpu.scopes.dispatch(histogram, frame: frame.texture, counts: buffer, to: $0) }
        #expect(read(buffer, as: UInt32.self, count: one.count) == one.map { 2 * $0 })
        #expect(try gpu.histogram(histogram, frame: frame.texture, reusing: buffer) == one)
    }

    @Test(arguments: [GPUScopes.SignalLayout.rgb, .yCbCr])
    func frozenScopeCounts(input: VideoScopeKernels.SignalLayout) async throws {
        let gpu = try await ScopeGPU()
        let width = 509, height = 523
        let edges: [Float] = [-.infinity, .infinity, .nan, -1, -0.5, -0.125, 0, 0.125, 0.5, 0.875, 1, 1.125]
        let boundarySamples = edges.flatMap { (edge: Float) -> [SIMD3<Double>] in
            [edge.nextDown, edge, edge.nextUp].flatMap { (code: Float) -> [SIMD3<Double>] in
                let value = Double(code)
                return [SIMD3<Double>(repeating: value), SIMD3<Double>(value, 0, 0),
                        SIMD3<Double>(0.5, value, 0), SIMD3<Double>(0.5, 0, value)]
            }
        }
        var random = ScopeRandom()
        let pixels = boundarySamples + (boundarySamples.count..<(width * height)).map { _ in
            SIMD3(random.unit() * 1.5 - 0.25, random.unit() * 1.5 - 0.5, random.unit() * 1.5 - 0.5)
        }
        let frame = try gpu.upload(pixels, width: width, height: height, format: .rgba32Float).texture
        // Captured before changing waveform accumulation on an Apple M1 Pro.
        let expected = input == .rgb ? [
            "Luma IRE": "fd29325c5abffa263aa6c123aac41a3b896b253d3597f97e5575c1ea8578316a",
            "RGB IRE parade": "e78c77286da08f7e56f9fc99429ed83d89e580501043a2d96296e2aca71c0aee",
            "Y′CbCr IRE parade": "b325271d69fb3c286b4b1e94dffbedd0ec82fda90672f88bb7eaf35282b8a407",
            "Luma PQ": "aea4702a309e59a09b22e30c01ee912888de9ed979ce5303cf94d7f7e692d4c2",
            "RGB PQ parade": "24a6cdbcd168abd3cd04be4d7ff697d4b418e30b9bff7be8cc7022e461181fd1",
            "Vectorscope": "e5e911cee25dc137ac5c945653673b5debe63ce8328b7a0e30f6612e0c840cef",
            "CIE xy": "49c2ba1d2c416fafb1e8cf409cf50bbbe05dfa177cdbd608d97911c54142b115",
            "CIE u′v′": "c6464759e0c091548db890b7142651d2ee6d43b3810f96c00909efa4ef514cda"
        ] : [
            "Luma IRE": "a46f81bbfb54464c48683629991b640fa9d6a1391c443ac852829a5a515c93d5",
            "RGB IRE parade": "a9a89e300cba31e481a7a56699b993d2997889585a5889a3cb999fde1957afd2",
            "Y′CbCr IRE parade": "c7d3395fd7e1766e524a51496be3e7e84978dedd562288ba215a6981796cf022",
            "Luma PQ": "932ac6e595e1de7890b43b902bb6c692aad3dcecfd03c6dc5a636b34a2524eae",
            "RGB PQ parade": "a1a979521a2cbb8571d986a1ffa83dcc079354464f3c4cd29f5ddb615634cf12",
            "Vectorscope": "12dde42ab3d53114b8b638e36ad973c898939b891306ee27bf1c4bfd41de7e5d"
        ]
        for scope in try fixtures(matrix: .bt2020NonConstant, input: input, size: 512, gain: 1.25) {
            let actual = try gpu.histogram(scope.gpu, frame: frame)
            let digest = actual.withUnsafeBytes {
                SHA256.hash(data: $0).map { String(format: "%02x", $0) }.joined()
            }
            #expect(digest == expected[scope.name], "\(scope.name) \(input)")
        }
    }

    @Test func falseColorBands() async throws {
        let gpu = try await ScopeGPU()
        let weights = try YCbCr(matrix: .bt709).lumaCoefficients
        let edges = Scope.FalseColor.bands().compactMap(\.upperLimit).flatMap { limit in
            let rounded = Float(limit)
            return [rounded.nextDown, rounded, rounded.nextUp].map(Double.init)
        }
        var random = ScopeRandom()
        let randomValues = (0..<65_536).map { _ in random.unit() * 1.2 - 0.1 }
        let invalid: [Double] = [.infinity, -.infinity, .nan]
        for format in [MTLPixelFormat.rgba32Float, .rgba16Float] {
            let values = edges + invalid + randomValues
            let direct = try gpu.upload(values.map { SIMD3($0, .nan, .infinity) }, width: 256,
                                        height: (values.count + 255) / 256, format: format)
            let directColors = try gpu.overlay(.relativeLuminance, frame: direct.texture)
            let directReference = direct.samples.map { expectedColor($0.x, format: format) }
            let directChanges = directColors.indices.filter { directColors[$0] != directReference[$0] }
            if let i = directChanges.first {
                Issue.record("Scalar \(format) at \(direct.samples[i].x): \(directColors[i]) vs \(directReference[i])")
            }
            #expect(directChanges.isEmpty)

            // Include targeted RGB samples within a few Float ulps of the cuts
            // and a broad input distribution, including signed RGB and invalid values.
            let rgb = (edges + invalid).map { SIMD3<Double>(repeating: $0) } + randomValues.map {
                SIMD3($0, random.unit(), random.unit())
            }
            let weighted = try gpu.upload(rgb, width: 256, height: (rgb.count + 255) / 256, format: format)
            let weightedColors = try gpu.overlay(.linearRGB(lumaWeights: weights), frame: weighted.texture)
            let lights = weighted.samples.map { simd_dot($0, weights) }
            var mismatches = 0, offBoundary = 0, unexpectedColor = 0
            for (color, light) in zip(weightedColors, lights) {
                let expected = expectedColor(light, format: format)
                if color != expected {
                    mismatches += 1
                    // A rounded luma dot product can only cross a nearby boundary.
                    // Absolute error is in relative scene-linear luminance units.
                    if !light.isFinite || !edges.contains(where: { abs($0 - light) <= 2e-7 }) {
                        offBoundary += 1
                    }
                    let lower = expectedColor(light - 2e-7, format: format)
                    let upper = expectedColor(light + 2e-7, format: format)
                    if color != lower && color != upper { unexpectedColor += 1 }
                }
            }
            #expect(offBoundary == 0)
            #expect(unexpectedColor == 0)
            print("False color \(format): scalar \(directChanges.count), weighted \(mismatches)/\(lights.count) pixel changes")
            #expect(mismatches <= 24)
        }
    }

    @Test func invalidResourcesAndConfiguration() async throws {
        let gpu = try await ScopeGPU()
        let raster = try Scope.Raster(width: 12, height: 9)
        let irregular = try Scope.Raster(width: 13, height: 9)
        #expect(throws: ColorError.self) { try Scope.Raster(width: 0, height: 6) }
        #expect(throws: ColorError.self) { try Scope.Raster(width: 4097, height: 6) }
        #expect(throws: ColorError.self) {
            try GPUScopes.Histogram.waveform(raster: irregular, layout: .rgbParade, matrix: .bt709, input: .rgb)
        }
        #expect(throws: ColorError.self) {
            try GPUScopes.Histogram.waveform(raster: raster, layout: .yCbCrParade, scale: .pq, matrix: .bt709, input: .rgb)
        }
        #expect(throws: ColorError.self) {
            try GPUScopes.Histogram.waveform(
                raster: raster, layout: .luma, limits: 1...1.nextUp, matrix: .bt709, input: .rgb)
        }
        #expect(throws: ColorError.self) {
            try GPUScopes.Histogram.vectorscope(size: 9, matrix: .bt709, input: .rgb, gain: .greatestFiniteMagnitude)
        }

        let scope = try GPUScopes.Histogram.vectorscope(size: 9, matrix: .bt709, input: .rgb)
        let good = try gpu.texture(.rgba16Float, width: 11, height: 5, usage: [.shaderRead, .shaderWrite])
        let wrongFormat = try gpu.texture(.rgba8Unorm, width: 11, height: 5, usage: [.shaderRead, .shaderWrite])
        let wrongSize = try gpu.texture(.rgba32Float, width: 11, height: 6, usage: .shaderWrite)
        let readOnly = try gpu.texture(.rgba16Float, width: 11, height: 5)
        let writeOnly = try gpu.texture(.rgba16Float, width: 11, height: 5, usage: .shaderWrite)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: 11, height: 5, mipmapped: false)
        descriptor.textureType = .type2DArray
        descriptor.arrayLength = 2
        descriptor.usage = .shaderRead
        let array = try #require(gpu.device.makeTexture(descriptor: descriptor))
        let tiny = try #require(gpu.device.makeBuffer(length: scope.byteCount - 1))
        for bad in [wrongFormat, array, writeOnly] {
            #expect(throws: ColorError.self) { try gpu.scopes.makeHistogramBuffer(for: scope, frame: bad) }
        }
        #expect(throws: ColorError.self) {
            try gpu.scopes.makeHistogramBuffer(for: scope, frame: good, storageMode: .memoryless)
        }
        let command = try #require(gpu.queue.makeCommandBuffer())
        let blit = try #require(command.makeBlitCommandEncoder())
        #expect(throws: ColorError.self) { try gpu.scopes.clear(tiny, for: scope, to: blit) }
        blit.endEncoding()
        let encoder = try #require(command.makeComputeCommandEncoder())
        defer { encoder.endEncoding() }
        #expect(throws: ColorError.self) { try gpu.scopes.dispatch(scope, frame: good, counts: tiny, to: encoder) }
        for bad in [wrongFormat, wrongSize, readOnly, good] {
            #expect(throws: ColorError.self) {
                try gpu.scopes.dispatchFalseColor(.relativeLuminance, frame: good, output: bad, to: encoder)
            }
        }
        let output = try gpu.texture(.rgba32Float, width: 11, height: 5, usage: .shaderWrite)
        #expect(throws: ColorError.self) {
            try gpu.scopes.dispatchFalseColor(.linearRGB(lumaWeights: [1, .nan, 0]), frame: good, output: output, to: encoder)
        }
    }

    #if !DEBUG
    @Test func fourKTiming() async throws {
        let gpu = try await ScopeGPU()
        let w = 3840, h = 2160
        let bars = Scope.ColorBar.allCases.map { SIMD4(SIMD3<Float16>($0.rgb(level: .percent75)), 1) }
        let frame = try gpu.texture(.rgba16Float, width: w, height: h)
        var pixels = [SIMD4<Float16>](repeating: .zero, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                if y < h / 2 {
                    pixels[y * w + x] = bars[x / (w / bars.count)]
                } else {
                    pixels[y * w + x] = [Float16((x + y) % 1024) / 1023, Float16((x + 3 * y) % 1024) / 1023,
                                         Float16((2 * x + y) % 1024) / 1023, 1]
                }
            }
        }
        gpu.replace(frame, with: pixels)
        print("4K RGBA16F scopes | \(scopeHardwareModel()) | \(gpu.device.name) | \(ProcessInfo.processInfo.operatingSystemVersionString)")
        for scope in try fixtures(matrix: .bt709, input: .rgb, size: 513) {
            let buffer = try gpu.scopes.makeHistogramBuffer(for: scope.gpu, frame: frame)
            try measureScope(scope.name) {
                try gpu.encode(clear: (scope.gpu, buffer)) {
                    try gpu.scopes.dispatch(scope.gpu, frame: frame, counts: buffer, to: $0)
                }
            }
        }
        let output = try gpu.texture(.rgba16Float, width: w, height: h, usage: .shaderWrite, storage: .private)
        let weights = try YCbCr(matrix: .bt709).lumaCoefficients
        try measureScope("False color RGB") {
            try gpu.encode {
                try gpu.scopes.dispatchFalseColor(.linearRGB(lumaWeights: weights), frame: frame, output: output, to: $0)
            }
        }
    }
    #endif
}

private let noBin = UInt32.max

private struct ScopeFixture {
    enum Reference {
        case waveform(VideoScopes.Waveform, VideoScopeKernels.SignalLayout)
        case vectorscope(VideoScopes.Vectorscope, VideoScopeKernels.SignalLayout)
        case chromaticity(VideoScopes.ChromaticityChart)
    }

    let name: String
    let gpu: VideoScopeKernels.Histogram
    let reference: Reference

    func bins(for pixels: [SIMD3<Double>], width: Int) -> [SIMD3<UInt32>] {
        func index(_ point: SIMD2<Int>?) -> UInt32 {
            point.map { UInt32($0.y * gpu.raster.width + $0.x) } ?? noBin
        }
        return pixels.enumerated().map { offset, pixel in
            var bins = SIMD3(repeating: noBin)
            switch reference {
            case .waveform(let wave, let input):
                let signal: VideoScopes.Signal = input == .rgb ? .rgb(pixel) : .yCbCr(pixel)
                if let values = wave.values(for: signal) {
                    for lane in 0..<wave.laneCount {
                        bins[lane] = index(wave.bin(column: offset % width, sourceWidth: width, lane: lane, value: values[lane]))
                    }
                }
            case .vectorscope(let vector, let input):
                let signal: VideoScopes.Signal = input == .rgb ? .rgb(pixel) : .yCbCr(pixel)
                bins.x = index(vector.chroma(for: signal).flatMap { vector.bin(for: $0) })
            case .chromaticity(let chart):
                bins.x = index(chart.coordinates(for: pixel).flatMap { chart.bin(for: $0) })
            }
            return bins
        }
    }
}

private func fixtures(
    matrix: CICPMatrixCoefficients, input: VideoScopeKernels.SignalLayout, size: Int, gain: Double = 1
) throws -> [ScopeFixture] {
    typealias Scope = VideoScopes
    typealias GPU = VideoScopeKernels.Histogram
    let layouts: [(String, Scope.Waveform.Layout, Scope.Waveform.Scale)] = [
        ("Luma IRE", .luma, .ire), ("RGB IRE parade", .rgbParade, .ire), ("Y′CbCr IRE parade", .yCbCrParade, .ire),
        ("Luma PQ", .luma, .pq), ("RGB PQ parade", .rgbParade, .pq)
    ]
    var cases = try layouts.map { name, layout, scale in
        let raster = try Scope.Raster(width: size * (layout == .luma ? 1 : 3), height: size)
        return ScopeFixture(
            name: name, gpu: try GPU.waveform(raster: raster, layout: layout, scale: scale, matrix: matrix, input: input),
            reference: .waveform(try Scope.Waveform(raster: raster, layout: layout, scale: scale, matrix: matrix), input))
    }
    cases.append(ScopeFixture(
        name: "Vectorscope", gpu: try GPU.vectorscope(size: size, matrix: matrix, input: input, gain: gain),
        reference: .vectorscope(try Scope.Vectorscope(size: size, matrix: matrix, gain: gain), input)))
    if input == .rgb {
        let encoding = try testEncoding(matrix)
        let raster = try Scope.Raster(width: size, height: size)
        for diagram in Scope.ChromaticityChart.Diagram.allCases {
            cases.append(ScopeFixture(
                name: diagram == .xy ? "CIE xy" : "CIE u′v′",
                gpu: try GPU.chromaticity(raster: raster, diagram: diagram, encoding: encoding),
                reference: .chromaticity(.init(raster: raster, diagram: diagram, encoding: encoding))))
        }
    }
    return cases
}

private func testEncoding(_ matrix: CICPMatrixCoefficients) throws -> RGBEncoding {
    // ITU-T H.273 Table 2, entries 1 and 9.
    let tone = try GrayEncoding(transfer: .gamma(1))
    if matrix == .bt709 {
        return try RGBEncoding(red: .init(0.64, 0.33), green: .init(0.30, 0.60), blue: .init(0.15, 0.06), tone: tone)
    }
    return try RGBEncoding(red: .init(0.708, 0.292), green: .init(0.170, 0.797), blue: .init(0.131, 0.046), tone: tone)
}

private func counts(_ bins: [SIMD3<UInt32>], size: Int) -> [UInt32] {
    var histogram = [UInt32](repeating: 0, count: size)
    for pixel in bins {
        for lane in 0..<3 where pixel[lane] != noBin {
            histogram[Int(pixel[lane])] += 1
        }
    }
    return histogram
}

private func expectedColor(_ light: Double, format: MTLPixelFormat) -> SIMD4<Float> {
    guard let band = VideoScopes.FalseColor.band(for: light) else { return .zero }
    let color = SIMD4(SIMD3<Float>(band.sRGB), 1)
    return format == .rgba16Float ? SIMD4<Float>(SIMD4<Float16>(color)) : color
}

private struct ScopeRandom {
    var state: UInt64 = 0x3C62_D692_31B7_05AF

    mutating func unit() -> Double {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return Double(state >> 40) / 16_777_216
    }
}

private struct ScopeGPU {
    let device: any MTLDevice
    let queue: any MTLCommandQueue
    let scopes: VideoScopeKernels

    init() async throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        self.device = device
        queue = try #require(device.makeCommandQueue())
        scopes = try await VideoScopeKernels.load(device: device)
    }

    func encode(
        clear: (VideoScopeKernels.Histogram, any MTLBuffer)? = nil,
        _ body: (any MTLComputeCommandEncoder) throws -> Void
    ) throws -> Double {
        let command = try #require(queue.makeCommandBuffer())
        if let (scope, counts) = clear {
            let blit = try #require(command.makeBlitCommandEncoder())
            do { try scopes.clear(counts, for: scope, to: blit) }
            catch {
                blit.endEncoding()
                throw error
            }
            blit.endEncoding()
        }
        let encoder = try #require(command.makeComputeCommandEncoder())
        do { try body(encoder) }
        catch {
            encoder.endEncoding()
            throw error
        }
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        if let error = command.error { throw error }
        try #require(command.status == .completed)
        return (command.gpuEndTime - command.gpuStartTime) * 1000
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

    func replace<T>(_ texture: any MTLTexture, with data: [T]) {
        data.withUnsafeBufferPointer { pixels in
            if let base = pixels.baseAddress {
                texture.replace(region: MTLRegionMake2D(0, 0, texture.width, texture.height), mipmapLevel: 0,
                                withBytes: base, bytesPerRow: texture.width * MemoryLayout<T>.stride)
            }
        }
    }

    func upload(
        _ data: [SIMD3<Double>], width: Int, height: Int, format: MTLPixelFormat
    ) throws -> (texture: any MTLTexture, samples: [SIMD3<Double>]) {
        let input = try texture(format, width: width, height: height)
        let padded = data + Array(repeating: SIMD3<Double>.zero, count: width * height - data.count)
        if format == .rgba16Float {
            let half = padded.map { SIMD4(SIMD3<Float16>($0), 0.25) }
            replace(input, with: half)
            return (input, half.map { SIMD3(Double($0.x), Double($0.y), Double($0.z)) })
        }
        let floats = padded.map { SIMD4(SIMD3<Float>($0), 0.25) }
        replace(input, with: floats)
        return (input, floats.map { SIMD3(Double($0.x), Double($0.y), Double($0.z)) })
    }

    func histogram(
        _ scope: VideoScopeKernels.Histogram, frame: any MTLTexture, reusing buffer: (any MTLBuffer)? = nil
    ) throws -> [UInt32] {
        let output = try buffer ?? scopes.makeHistogramBuffer(for: scope, frame: frame, storageMode: .shared)
        _ = try encode(clear: (scope, output)) { try scopes.dispatch(scope, frame: frame, counts: output, to: $0) }
        return read(output, as: UInt32.self, count: scope.raster.width * scope.raster.height)
    }

    func makeBinProbe() throws -> any MTLComputePipelineState {
        // Reuse the shipping bin mapper. One slot per texel lets the test count
        // actual bin moves, including moves that cancel in the histogram.
        let source = VideoScopeKernels.source + """

            kernel void scopeProbe(
                texture2d<float, access::read> frame [[texture(0)]],
                device uint3* result [[buffer(0)]],
                constant PrismScopeUniforms& u [[buffer(1)]],
                uint2 p [[thread_position_in_grid]]
            ) {
                uint width = frame.get_width();
                result[p.y * width + p.x] = scopeBins(frame.read(p).xyz, p.x, width, u);
            }
            """
        let library = try device.makeLibrary(source: source, options: VideoUniforms.compileOptions())
        let function = try #require(library.makeFunction(name: "scopeProbe"))
        return try device.makeComputePipelineState(function: function)
    }

    func bins(
        _ scope: VideoScopeKernels.Histogram, frame: any MTLTexture, probe: any MTLComputePipelineState
    ) throws -> [SIMD3<UInt32>] {
        let size = frame.width * frame.height
        let bytes = size * MemoryLayout<SIMD3<UInt32>>.stride
        let output = try #require(device.makeBuffer(length: bytes, options: .storageModeShared))
        _ = try encode { encoder in
            encoder.setComputePipelineState(probe)
            encoder.setTexture(frame, index: 0)
            encoder.setBuffer(output, offset: 0, index: 0)
            VideoScopeKernels.bindHistogramUniforms(scope, to: encoder)
            encoder.dispatchThreads(.init(width: frame.width, height: frame.height, depth: 1),
                                    threadsPerThreadgroup: .init(width: probe.threadExecutionWidth, height: 1, depth: 1))
        }
        return read(output, as: SIMD3<UInt32>.self, count: size)
    }

    func overlay(_ input: VideoScopeKernels.FalseColorInput, frame: any MTLTexture) throws -> [SIMD4<Float>] {
        let output = try texture(frame.pixelFormat, width: frame.width, height: frame.height, usage: .shaderWrite)
        _ = try encode { try scopes.dispatchFalseColor(input, frame: frame, output: output, to: $0) }
        let size = frame.width * frame.height
        let region = MTLRegionMake2D(0, 0, frame.width, frame.height)
        if output.pixelFormat == .rgba16Float {
            var data = [SIMD4<Float16>](repeating: .zero, count: size)
            data.withUnsafeMutableBufferPointer {
                if let base = $0.baseAddress {
                    output.getBytes(base, bytesPerRow: frame.width * 8, from: region, mipmapLevel: 0)
                }
            }
            return data.map(SIMD4<Float>.init)
        }
        var data = [SIMD4<Float>](repeating: .zero, count: size)
        data.withUnsafeMutableBufferPointer {
            if let base = $0.baseAddress {
                output.getBytes(base, bytesPerRow: frame.width * 16, from: region, mipmapLevel: 0)
            }
        }
        return data
    }
}

private func read<T>(_ buffer: any MTLBuffer, as type: T.Type, count: Int) -> [T] {
    Array(UnsafeBufferPointer(start: buffer.contents().bindMemory(to: type, capacity: count), count: count))
}

#if !DEBUG
private func scopeHardwareModel() -> String {
    var size = 0
    guard sysctlbyname("hw.model", nil, &size, nil, 0) == 0, size > 0 else { return "model unavailable" }
    var buffer = [CChar](repeating: 0, count: size)
    guard sysctlbyname("hw.model", &buffer, &size, nil, 0) == 0, size <= buffer.count else { return "model unavailable" }
    return String(decoding: buffer.prefix { $0 != 0 }.map(UInt8.init(bitPattern:)), as: UTF8.self)
}

private func measureScope(_ name: String, _ encode: () throws -> Double) throws {
    for _ in 0..<8 { _ = try encode() }
    let times = try (0..<32).map { _ in try encode() }.sorted()
    let mean = times.reduce(0, +) / Double(times.count)
    let p95 = times[Int(ceil(Double(times.count) * 0.95)) - 1]
    print("4K \(name): mean \(mean) ms, p95 \(p95) ms (8 warm-up, \(times.count) measured)")
    #expect(times[0] > 0)
    #expect(p95 < 16, "\(name) 4K p95 frame budget")
}
#endif
