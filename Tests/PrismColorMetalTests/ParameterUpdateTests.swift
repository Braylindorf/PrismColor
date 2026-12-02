import Foundation
import Metal
import PrismColorCore
import PrismColorMetal
import Testing

@Suite struct ParameterUpdateTests {
    @Test func animatedGradesReuseTablesAndPipeline() async throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let width = 4, height = 2
        let descriptor = try VideoSourceDescriptor(
            pixelFormat: "RGfA".utf8.reduce(0) { $0 << 8 | UInt32($1) }, width: width, height: height,
            layout: .interleavedRGBA, chroma: .yuv444, packing: .normalizedFloat,
            signal: VideoSignalDescription(primaries: .bt2020, transfer: .linear, matrix: .identity, range: .full),
            hasAlpha: true)
        let textureDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba32Float, width: width, height: height, mipmapped: false)
        textureDescriptor.storageMode = .shared
        textureDescriptor.usage = .shaderRead
        let input = try #require(device.makeTexture(descriptor: textureDescriptor))
        let samples: [SIMD4<Float>] = [
            SIMD4(-0.10, 0.18, 0.05, 0.25), SIMD4(0.12, 0.40, 1.25, 0.5),
            SIMD4(0.82, 0.53, 0.30, 0.75), SIMD4(0.18, 0.18, 0.18, 1),
            SIMD4(0.60, 0.30, 0.05, 1), SIMD4(1.25, 0.52, -0.10, 0),
            SIMD4(0.98, 0.80, 0.72, 1), SIMD4(0.03, 0.65, 0.30, 0.9),
        ]
        let region = MTLRegionMake2D(0, 0, width, height)
        let bytesPerRow = width * MemoryLayout<SIMD4<Float>>.stride
        samples.withUnsafeBytes {
            input.replace(region: region, mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: bytesPerRow)
        }
        textureDescriptor.usage = .shaderWrite
        let updatedOutput = try #require(device.makeTexture(descriptor: textureDescriptor))
        let freshOutput = try #require(device.makeTexture(descriptor: textureDescriptor))

        func kernel(_ t: Double) throws -> FusedVideoKernel {
            let color = try gradePipeline(t, source: .video(descriptor, encoding: ColorPipeline.linearRec2020))
            return try FusedVideoKernel(descriptor: descriptor, plan: color.plan, alpha: .straight)
        }
        func outputBits(_ texture: any MTLTexture) -> [SIMD4<UInt32>] {
            var bits = [SIMD4<UInt32>](repeating: .zero, count: width * height)
            bits.withUnsafeMutableBytes {
                texture.getBytes($0.baseAddress!, bytesPerRow: bytesPerRow, from: region, mipmapLevel: 0)
            }
            return bits
        }

        let first = try kernel(0)
        let cache = try PipelineCache(device: device)
        let request = try first.request(device: device)
        let pipeline = try await cache.pipeline(request)
        let tables = try MetalTables(first.program, device: device)
        let buffer = tables.coefficients
        let texture = tables.table
        let frameCount = 1_000
        var previousBits: [SIMD4<UInt32>]? = nil
        #if !DEBUG
        let clock = ContinuousClock()
        var updateTime = Duration.zero
        #endif

        for frame in 0..<frameCount {
            let frameKernel = frame == 0 ? first : try kernel(Double(frame) / Double(frameCount - 1))
            try #require(tables.sharesKernel(with: frameKernel.program), "Frame \(frame)")
            try #require(frameKernel.source == first.source, "Frame \(frame)")
            try #require(cache.prepare(request).pipeline === pipeline, "Frame \(frame)")
            if frame > 0 {
                #if !DEBUG
                let start = clock.now
                #endif
                try tables.update(from: frameKernel.program)
                #if !DEBUG
                updateTime += start.duration(to: clock.now)
                #endif
            }
            try #require(tables.coefficients === buffer && tables.table === texture, "Frame \(frame)")

            let fresh = try MetalTables(frameKernel.program, device: device)
            let command = try #require(queue.makeCommandBuffer())
            let encoder = try #require(command.makeComputeCommandEncoder())
            encoder.setComputePipelineState(pipeline)
            encoder.setTexture(input, index: 0)
            encoder.setTexture(input, index: 1)
            withUnsafeBytes(of: frameKernel.uniforms) { encoder.setBytes($0.baseAddress!, length: $0.count, index: 1) }
            for (bindings, output) in [(tables, updatedOutput), (fresh, freshOutput)] {
                bindings.bind(to: encoder)
                encoder.setTexture(output, index: 3)
                encoder.dispatchThreads(MTLSize(width: width, height: height, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: width, height: height, depth: 1))
            }
            encoder.endEncoding()
            command.commit()
            await command.completed()
            try #require(command.status == .completed, "Frame \(frame): \(String(describing: command.error))")
            let bits = outputBits(updatedOutput)
            #expect(bits == outputBits(freshOutput), "Frame \(frame)")
            #expect(bits != previousBits, "Frame \(frame)")
            previousBits = bits
        }

        #expect(cache.compileCount == 1 && cache.count == 1)
        #if !DEBUG
        let elapsed = updateTime.components
        let nanoseconds = (Double(elapsed.seconds) * 1e9 + Double(elapsed.attoseconds) / 1e9) / Double(frameCount - 1)
        print("MetalTables: \(frameCount) frames, \(cache.compileCount) compile, \(nanoseconds) ns/update mean")
        #endif
    }

    @Test func structuralChangesLeaveCoefficientsUntouched() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let source = ColorPipeline.Source.scene(ColorPipeline.linearRec2020)
        let base = try MetalProgram(gradePipeline(0, source: source).plan)
        let tables = try MetalTables(base, device: device)
        let original = coefficientBytes(tables)
        let addedCurve = try MetalProgram(gradePipeline(0.5, source: source, addCurve: true).plan)
        let addedPoint = try MetalProgram(gradePipeline(0.5, source: source, addPoint: true).plan)
        let changedStyle = try MetalProgram(gradePipeline(0.5, source: source, style: .clamped).plan)
        func expectRejection(_ program: MetalProgram, error: MetalTables.UpdateError) {
            #expect(program.source != base.source)
            #expect(!tables.sharesKernel(with: program))
            #expect(throws: error) { try tables.update(from: program) }
            #expect(coefficientBytes(tables) == original)
        }
        for program in [addedCurve, addedPoint] {
            expectRejection(program, error: .coefficientCountMismatch(
                expected: base.coefficients.count, actual: program.coefficients.count))
        }
        #expect(changedStyle.coefficients.count == base.coefficients.count)
        expectRejection(changedStyle, error: .kernelSourceMismatch)
    }

    @Test func inkTableUpdatesInPlaceAndRejectsGridChanges() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        func program(grid: Int, seed: UInt16, slope: Double) throws -> MetalProgram {
            let values = (0..<(grid * grid * grid * grid * 3)).map { seed + UInt16($0) }
            let lookup = try LookupTable(grid: [grid, grid, grid, grid], outputs: 3, data: values.withUnsafeBytes { Data($0) })
            let cdl = try CDLParameters(slope: SIMD3(repeating: slope), style: .unclamped)
            return try MetalProgram(TransformPlan(inputs: 4, stages: [.lookup(lookup), .cdl(cdl)]))
        }
        func texels(_ texture: any MTLTexture) -> [SIMD4<UInt16>] {
            var pixels = [SIMD4<UInt16>](repeating: .zero, count: texture.width * texture.height * texture.depth)
            let bytesPerRow = texture.width * MemoryLayout<SIMD4<UInt16>>.stride
            pixels.withUnsafeMutableBytes {
                texture.getBytes($0.baseAddress!, bytesPerRow: bytesPerRow, bytesPerImage: bytesPerRow * texture.height,
                                 from: MTLRegionMake3D(0, 0, 0, texture.width, texture.height, texture.depth),
                                 mipmapLevel: 0, slice: 0)
            }
            return pixels
        }

        let base = try program(grid: 2, seed: 100, slope: 1)
        let edited = try program(grid: 2, seed: 500, slope: 0.75)
        let newGrid = try program(grid: 3, seed: 900, slope: 0.5)
        let tables = try MetalTables(base, device: device)
        let texture = tables.table
        let buffer = tables.coefficients
        #expect(tables.sharesKernel(with: edited))
        try tables.update(from: edited)
        #expect(tables.table === texture && tables.coefficients === buffer)
        #expect(texels(texture) == edited.table)
        let editedCoefficients = edited.coefficients.withUnsafeBytes { Data($0) }
        #expect(coefficientBytes(tables) == editedCoefficients)

        #expect(newGrid.source == base.source && newGrid.coefficients.count == base.coefficients.count)
        #expect(!tables.sharesKernel(with: newGrid))
        #expect(throws: MetalTables.UpdateError.tableGridMismatch(expected: 2, actual: 3)) {
            try tables.update(from: newGrid)
        }
        #expect(texels(texture) == edited.table)
        #expect(coefficientBytes(tables) == editedCoefficients)
    }
}

private func gradePipeline(
    _ t: Double, source: ColorPipeline.Source, addCurve: Bool = false, addPoint: Bool = false,
    style: CDLParameters.Style = .unclamped
) throws -> ColorPipeline {
    let encoding = ColorPipeline.linearRec2020
    let cdl = try CDLParameters(slope: SIMD3(1 + 0.1 * t, 1, 1 - 0.1 * t), offset: SIMD3(0, 0.01 * t, 0),
                                power: SIMD3(1, 1 + 0.1 * t, 1), saturation: 1 - 0.2 * t, style: style)
    let primary = try PrimaryGrade(encoding: encoding, exposureStops: 0.5 * t, contrast: 1 + 0.2 * t,
                                   saturation: 1 + 0.1 * t, masterOffset: 0.02 * t)
    var points: [SIMD2<Double>] = [SIMD2(0, 0), SIMD2(0.4 - 0.1 * t, 0.4 + 0.15 * t), SIMD2(1, 1)]
    if addPoint { points.insert(SIMD2(0.75, 0.8), at: 2) }
    let master = try MonotoneSpline(points: points)
    let curves = try ToneCurves(master: master, red: addCurve ? master : nil)
    let looks = ColorPipeline.Looks(cdl: .cdl(cdl), operations: [
        .init(stages: [.primaryGrade(primary), .toneCurves(curves)], in: encoding),
    ])
    return try ColorPipeline(source: source, workingSpace: encoding, looks: looks, view: .bypass, display: .export(encoding))
}

private func coefficientBytes(_ tables: MetalTables) -> Data {
    Data(bytes: tables.coefficients.contents(), count: tables.coefficients.length)
}
