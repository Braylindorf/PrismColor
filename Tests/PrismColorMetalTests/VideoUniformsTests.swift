import Foundation
import Metal
import PrismColorCore
import PrismColorMetal
import Testing
import simd

private func run(
    _ source: String, kernel: String, device: any MTLDevice, options: MTLCompileOptions? = nil,
    threads: Int, encode: (any MTLComputeCommandEncoder) throws -> Void
) throws {
    let library = try device.makeLibrary(source: source, options: options)
    let function = try #require(library.makeFunction(name: kernel))
    let pipeline = try device.makeComputePipelineState(function: function)
    let queue = try #require(device.makeCommandQueue())
    let command = try #require(queue.makeCommandBuffer())
    let encoder = try #require(command.makeComputeCommandEncoder())
    encoder.setComputePipelineState(pipeline)
    try encode(encoder)
    encoder.dispatchThreads(.init(width: threads, height: 1, depth: 1), threadsPerThreadgroup: .init(width: 32, height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    #expect(command.status == .completed)
}

/// Every field written on the CPU reads back from the same field on the GPU, so the Swift and MSL layouts agree.
@Test func videoUniformLayoutMatchesMetal() throws {
    #expect(MemoryLayout<VideoSourceUniforms>.size == 32 && MemoryLayout<VideoUniformStage>.size == 64)
    #expect(MemoryLayout<VideoUniforms>.size == 2096 && MemoryLayout<VideoUniforms>.offset(of: \.stages) == 48)
    var uniforms = VideoUniforms()
    uniforms.source.layout = 1
    uniforms.source.chroma = 2
    uniforms.source.hasAlpha = 3
    uniforms.source.signalStageCount = 4
    uniforms.source.chromaOffset = SIMD2(5.5, 6.5)
    uniforms.source.size = SIMD2(7, 8)
    uniforms.stageCount = 9
    uniforms.alphaMode = 10
    uniforms.alphaThreshold = 11.5
    uniforms.outputs = 12
    var expected: [UInt32] = [2096, 1, 2, 3, 4, Float(5.5).bitPattern, Float(6.5).bitPattern, 7, 8, 9, 10,
                              Float(11.5).bitPattern, 12]
    for i in 0..<VideoUniforms.maximumStages {
        var stage = VideoUniformStage()
        let base = UInt32(1000 + 100 * i)
        (stage.kind, stage.channel, stage.function, stage.flags) = (base, base + 1, base + 2, base + 3)
        stage.row0 = SIMD4((4..<8).map { Float(base) + Float($0) })
        stage.row1 = SIMD4((8..<12).map { Float(base) + Float($0) })
        stage.row2 = SIMD4((12..<16).map { Float(base) + Float($0) })
        uniforms.stages[i] = stage
        expected += [base, base + 1, base + 2, base + 3] + (4..<16).map { (Float(base) + Float($0)).bitPattern }
    }
    let source = "#include <metal_stdlib>\nusing namespace metal;\n" + VideoUniforms.mslSource + """
        kernel void probe(constant PrismVideoUniforms& u [[buffer(0)]], device uint* out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
            if (i != 0) return;
            out[0] = sizeof(PrismVideoUniforms);
            out[1] = u.source.layout; out[2] = u.source.chroma; out[3] = u.source.hasAlpha; out[4] = u.source.signalStageCount;
            out[5] = as_type<uint>(u.source.chromaOffset.x); out[6] = as_type<uint>(u.source.chromaOffset.y);
            out[7] = u.source.size.x; out[8] = u.source.size.y;
            out[9] = u.stageCount; out[10] = u.alphaMode; out[11] = as_type<uint>(u.alphaThreshold); out[12] = u.outputs;
            for (uint s = 0; s < 32; ++s) {
                device uint* o = out + 13 + 16 * s;
                PrismVideoStage t = u.stages[s];
                o[0] = t.kind; o[1] = t.channel; o[2] = t.function; o[3] = t.flags;
                for (uint j = 0; j < 4; ++j) { o[4+j] = as_type<uint>(t.row0[j]); o[8+j] = as_type<uint>(t.row1[j]); o[12+j] = as_type<uint>(t.row2[j]); }
            }
        }
        """
    let device = try #require(MTLCreateSystemDefaultDevice())
    let output = try #require(device.makeBuffer(length: expected.count * 4))
    try run(source, kernel: "probe", device: device, options: VideoUniforms.compileOptions(), threads: 1) { encoder in
        withUnsafeBytes(of: &uniforms) { encoder.setBytes($0.baseAddress!, length: $0.count, index: 0) }
        encoder.setBuffer(output, offset: 0, index: 1)
    }
    let actual = Array(UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: UInt32.self), count: expected.count))
    #expect(actual == expected)
}

@Test func sourceUniformsFromDescriptor() throws {
    let descriptor = try VideoSourceDescriptor(
        pixelFormat: 0, width: 3840, height: 2160, layout: .biPlanarYCbCr, chroma: .yuv420, packing: .msbPacked(bits: 10),
        signal: VideoSignalDescription(primaries: .bt2020, transfer: .pq, matrix: .bt2020NonConstant, chromaLocation: .topLeft),
        hasAlpha: false)
    let uniforms = VideoSourceUniforms(descriptor)
    #expect(VideoSourceUniforms(descriptor, behavior: .v1) == uniforms)
    #expect(uniforms.layout == 0 && uniforms.chroma == 2 && uniforms.hasAlpha == 0 && uniforms.size == SIMD2(3840, 2160))
    #expect(uniforms.chromaOffset == SIMD2<Float>(ChromaLocation.topLeft.lumaOffset(for: .yuv420)))
    let video = VideoUniforms(source: uniforms, alpha: .associatedEmissive(threshold: 0.25))
    #expect(video.alphaMode == 2 && video.alphaThreshold == 0.25)
    #expect(VideoUniforms(source: uniforms, alpha: .associatedLinear).alphaMode == 1)
}

/// The fetch function declared in prep compiles against the uniform declarations with the video options.
@Test func fetchFunctionCompiles() throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let source = "#include <metal_stdlib>\nusing namespace metal;\n" + VideoUniforms.mslSource + VideoSourceKernel.fetchSource + """
        kernel void fetch(texture2d<float, access::read> p0 [[texture(0)]], texture2d<float, access::read> p1 [[texture(1)]],
                          constant PrismVideoUniforms& u [[buffer(0)]], device float4* out [[buffer(1)]],
                          uint2 p [[thread_position_in_grid]]) {
            out[p.y * u.source.size.x + p.x] = prismFetchSource(p0, p1, u.source, p);
        }
        """
    let library = try device.makeLibrary(source: source, options: VideoUniforms.compileOptions())
    #expect(library.makeFunction(name: "fetch") != nil)
}

/// BT.2020 constant luminance on the device against the CPU Double reference, with video compile options.
@Test func constantLuminanceOnDevice() throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let queue = try #require(device.makeCommandQueue())
    let conversion = BT2020ConstantLuminance()
    let steps = stride(from: -0.1, through: 1.1, by: 0.025).map { $0 }
    let rgb = steps.flatMap { r in steps.flatMap { g in steps.map { b in SIMD3(r, g, b) } } }
    var worst = SIMD2<Double>.zero
    for inverse in [false, true] {
        let plan = try TransformPlan(inputs: 3, stages: [.constantLuminance(inverse: inverse)])
        let resources = try MetalResources(MetalProgram(plan), device: device, options: VideoUniforms.compileOptions())
        let inputs = rgb.map { inverse ? conversion.encode($0) : $0 }
        let input = inputs.map { SIMD4<Float>(SIMD3<Float>($0), 0) }
        let buffer = try #require(device.makeBuffer(bytes: input, length: input.count * 16))
        let output = try #require(device.makeBuffer(length: input.count * 16))
        let command = try #require(queue.makeCommandBuffer())
        let encoder = try #require(command.makeComputeCommandEncoder())
        encoder.setComputePipelineState(resources.samples)
        encoder.setBuffer(buffer, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        resources.bindTables(to: encoder)
        encoder.dispatchThreads(.init(width: input.count, height: 1, depth: 1), threadsPerThreadgroup: .init(width: 64, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        let result = UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: SIMD4<Float>.self), count: input.count)
        for (sample, gpu) in zip(inputs, result) {
            // Reference from the Float-rounded input the GPU received.
            let x = SIMD3<Double>(SIMD3<Float>(sample))
            let expected = inverse ? conversion.decode(x) : conversion.encode(x)
            // 12-bit narrow-range code values (docs/video.md "Accuracy budgets"): R′G′B′ and Y′ excursion 3504, color differences 3584.
            let scale = inverse ? SIMD3<Double>(repeating: 3504) : SIMD3(3504, 3584, 3584)
            let error = simd_reduce_max(simd_abs((SIMD3<Double>(SIMD3<Float>(gpu.x, gpu.y, gpu.z)) - expected) * scale))
            worst[inverse ? 1 : 0] = max(worst[inverse ? 1 : 0], error)
        }
    }
    print("Constant luminance Metal maximum 12-bit code error forward", worst.x, "inverse", worst.y)
    #expect(worst.x < 0.01 && worst.y < 0.01)
}

/// The shared alpha helpers agree with `AlphaPolicy.referenceEvaluate` for a nonlinear plan.
@Test func alphaHelpersMatchReference() throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let plan = try TransformPlan(inputs: 3, stages: [.transfer(channel: 0, function: .gamma(2), encoding: false),
                                                     .transfer(channel: 1, function: .sRGB, encoding: false)])
    let program = try MetalProgram(plan)
    let source = "#include <metal_stdlib>\nusing namespace metal;\n" + VideoUniforms.mslSource + VideoSourceKernel.alphaSource
        + MetalProgram.helperSource + program.function(named: "colorPlan") + """
        kernel void alpha(device const float4* input [[buffer(2)]], device float4* out [[buffer(3)]],
                          texture3d<float> table [[texture(2)]], device const float* curves [[buffer(0)]],
                          constant PrismVideoUniforms& u [[buffer(1)]], uint i [[thread_position_in_grid]]) {
            float4 s = input[i];
            out[i] = prismAlphaOut(colorPlan(prismAlphaIn(s, u), table, curves), s.w, u);
        }
        """
    let samples: [SIMD4<Float>] = [[0.5, 0.25, 0.125, 0], [0.6, 0.2, 0.1, 0.5], [0.5, 0.3, 0, 0.01], [0.9, 0.9, 0.9, 1]]
    let tables = try MetalTables(program, device: device)
    for policy in [AlphaPolicy.straight, .associatedEmissive(), .associatedEmissive(threshold: 0.01)] {
        var uniforms = VideoUniforms(source: VideoSourceUniforms(), alpha: policy)
        let input = try #require(device.makeBuffer(bytes: samples, length: samples.count * 16))
        let output = try #require(device.makeBuffer(length: samples.count * 16))
        try run(source, kernel: "alpha", device: device, options: VideoUniforms.compileOptions(), threads: samples.count) { encoder in
            tables.bind(to: encoder)
            withUnsafeBytes(of: &uniforms) { encoder.setBytes($0.baseAddress!, length: $0.count, index: 1) }
            encoder.setBuffer(input, offset: 0, index: 2)
            encoder.setBuffer(output, offset: 0, index: 3)
        }
        let gpu = UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: SIMD4<Float>.self), count: samples.count)
        for (sample, result) in zip(samples, gpu) {
            let expected = try policy.referenceEvaluate(plan, SIMD4<Double>(sample))
            // Linear values, relative above 1 and absolute below (docs/video.md "Accuracy budgets"): 1e-6 covers Float pow and the one
            // division. Unassociating alpha 0.01 makes values near 30, where Float sRGB decode differs by 5e-7.
            let error = simd_abs(SIMD4<Double>(result) - expected) / simd_max(simd_abs(expected), SIMD4(repeating: 1))
            #expect(simd_reduce_max(error) < 1e-6, "\(policy) \(sample) \(result) \(expected)")
        }
    }
}

/// Every video transfer function on the device with `VideoUniforms.compileOptions()` against CPU `Double`,
/// over codes 0…1 and linear light from 0 to each curve's own decode of code 1 (10,000 cd/m² for PQ).
@Test func videoTransfersOnDevice() throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let queue = try #require(device.makeCommandQueue())
    var functions: [TransferFunction] = [.sRGB, .bt709, .bt2020TwelveBit, .pq, .hlg, .vLog, .gamma(2.4)]
    functions += [LogCurve.sLog3, .logC4, .acesCCT, .davinciIntermediate, .log3G10, .canonLog2, .canonLog3,
                  .blackmagicFilmGen5, .fLog, .fLog2, .nLog, .dLog].map(TransferFunction.log)
    functions += [160, 800, 1600].compactMap(LogC3ExposureIndex.init).map { .log(.logC3($0)) }
    var worstCode = 0.0, worstLinear = 0.0
    for function in functions {
        let plan = try TransformPlan(inputs: 3, stages: [
            .transfer(channel: 0, function: function, encoding: false),
            .transfer(channel: 1, function: function, encoding: true),
        ])
        let resources = try MetalResources(MetalProgram(plan), device: device, options: VideoUniforms.compileOptions())
        let n = 1024
        let top = function.decode(1.0)
        let codes = (0...n).map { Float($0) / Float(n) }
        let linear = (0...n).map { Float(top * Double($0) / Double(n)) }
        let input = zip(codes, linear).map { SIMD4<Float>($0, $1, 0, 0) }
        let buffer = try #require(device.makeBuffer(bytes: input, length: input.count * 16))
        let output = try #require(device.makeBuffer(length: input.count * 16))
        let command = try #require(queue.makeCommandBuffer())
        let encoder = try #require(command.makeComputeCommandEncoder())
        encoder.setComputePipelineState(resources.samples)
        encoder.setBuffer(buffer, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        resources.bindTables(to: encoder)
        encoder.dispatchThreads(.init(width: input.count, height: 1, depth: 1), threadsPerThreadgroup: .init(width: 64, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        let result = UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: SIMD4<Float>.self), count: input.count)
        var code = 0.0, light = 0.0
        for (sample, gpu) in zip(input, result) {
            let decoded = function.decode(Double(sample.x)), encoded = function.encode(Double(sample.y))
            // Linear light: relative above 1% of the curve's code-1 value, absolute (as a fraction of it) below.
            light = max(light, abs(Double(gpu.x) - decoded) / max(abs(decoded), 0.01 * top))
            // Encoded signal: full-range 12-bit code values (docs/video.md "Accuracy budgets").
            code = max(code, abs(Double(gpu.y) - encoded) * 4095)
        }
        print("Video transfer \(function): decode relative \(light), encode 12-bit codes \(code)")
        if function == .pq {
            // Float ST 2084 decode cancels in c2 − c3·E^(1/m2) near white: 9.0e-5 relative with fast or precise
            // functions alike; encode measures 0.047 12-bit codes with fast functions (0.037 precise).
            #expect(light < 2e-4 && code < 0.1)
        } else {
            // Measured at most 1.8e-6 relative (LogC4) and 0.0008 12-bit codes (sRGB) with fast functions.
            #expect(light < 5e-6 && code < 0.002, "\(function)")
        }
        worstCode = max(worstCode, code)
        worstLinear = max(worstLinear, light)
    }
    print("Video transfers on device: worst decode relative \(worstLinear), worst encode 12-bit codes \(worstCode)")
}
