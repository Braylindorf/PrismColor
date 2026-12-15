import Metal
import PrismColorCore
import Synchronization

/// GPU scopes for straight, full-resolution video textures. Load once on each device before encoding frames.
public struct VideoScopeKernels: Sendable {
    public enum SignalLayout: Sendable {
        /// Range-decoded R′, G′, B′ in texture lanes 0–2.
        case rgb
        /// Range-decoded Y′, Cb, Cr in texture lanes 0–2, with signed chroma.
        case yCbCr
    }

    public enum FalseColorInput: Sendable {
        /// Texture lane 0 holds relative scene-linear luminance.
        case relativeLuminance
        /// Texture lanes 0–2 hold relative scene-linear RGB. Supply its luminance coefficients.
        case linearRGB(lumaWeights: SIMD3<Double>)
    }

    /// A validated histogram configuration. Changes to the configuration do not compile a pipeline.
    public struct Histogram: Sendable {
        public let raster: VideoScopes.Raster
        public var byteCount: Int { raster.width * raster.height * MemoryLayout<UInt32>.stride }

        private enum Mode: UInt32 {
            case lumaIRE, rgbIRE, yCbCrIRE, lumaPQ, rgbPQ, vectorscope, xy, uvPrime
        }

        fileprivate var uniforms: HistogramUniforms

        private init(raster: VideoScopes.Raster, mode: Mode, input: SignalLayout = .rgb) {
            self.raster = raster
            uniforms = HistogramUniforms(
                size: SIMD2(UInt32(raster.width), UInt32(raster.height)),
                mode: mode.rawValue, yCbCr: input == .yCbCr ? 1 : 0)
        }

        public static func waveform(
            raster: VideoScopes.Raster, layout: VideoScopes.Waveform.Layout,
            scale: VideoScopes.Waveform.Scale = .ire, limits: ClosedRange<Double>? = nil,
            matrix: CICPMatrixCoefficients, input: SignalLayout,
            behavior: VideoBehaviorVersion = .v1
        ) throws -> Histogram {
            let reference = try VideoScopes.Waveform(
                raster: raster, layout: layout, scale: scale, limits: limits, matrix: matrix, behavior: behavior)
            let lo = Float(reference.limits.lowerBound)
            let hi = Float(reference.limits.upperBound)
            let span = Float(reference.limits.upperBound - reference.limits.lowerBound)
            guard lo.isFinite, hi.isFinite, lo < hi, span.isFinite, span > 0 else {
                throw ColorError("Waveform limits and span must fit in Float.")
            }
            let mode: Mode
            switch (behavior, layout, scale) {
            case (.v1, .luma, .ire), (.v2, .luma, .ire): mode = .lumaIRE
            case (.v1, .rgbParade, .ire), (.v2, .rgbParade, .ire): mode = .rgbIRE
            case (.v1, .yCbCrParade, .ire), (.v2, .yCbCrParade, .ire): mode = .yCbCrIRE
            case (.v1, .luma, .pq), (.v2, .luma, .pq): mode = .lumaPQ
            case (.v1, .rgbParade, .pq), (.v2, .rgbParade, .pq): mode = .rgbPQ
            case (.v1, .yCbCrParade, .pq), (.v2, .yCbCrParade, .pq): throw ColorError("PQ luminance is undefined for a Y′CbCr parade.")
            }
            let ycc = try YCbCr(matrix: matrix, behavior: behavior)
            var histogram = Histogram(raster: raster, mode: mode, input: input)
            histogram.uniforms.laneWidth = UInt32(reference.laneWidth)
            histogram.uniforms.parameters = SIMD4(lo, hi, span, 0)
            if (mode == .lumaIRE || mode == .yCbCrIRE) && input == .rgb {
                histogram.uniforms.setMatrix(ycc.encodeStage())
            } else if (mode == .rgbIRE || scale == .pq) && input == .yCbCr {
                histogram.uniforms.setMatrix(ycc.decodeStage())
            }
            histogram.uniforms.luma = SIMD4(SIMD3<Float>(ycc.lumaCoefficients), 0)
            return histogram
        }

        public static func vectorscope(
            size: Int, matrix: CICPMatrixCoefficients, input: SignalLayout, gain: Double = 1,
            behavior: VideoBehaviorVersion = .v1
        ) throws -> Histogram {
            let reference = try VideoScopes.Vectorscope(size: size, matrix: matrix, gain: gain, behavior: behavior)
            let floatGain = Float(reference.gain)
            guard floatGain.isFinite, floatGain > 0 else { throw ColorError("Vectorscope gain must fit in Float.") }
            let mode: Mode
            switch behavior {
            case .v1, .v2: mode = .vectorscope
            }
            var histogram = Histogram(raster: reference.raster, mode: mode, input: input)
            histogram.uniforms.parameters.w = floatGain
            if input == .rgb {
                histogram.uniforms.setMatrix(try YCbCr(matrix: matrix, behavior: behavior).encodeStage())
            }
            return histogram
        }

        /// Texture lanes 0–2 hold relative straight linear RGB in the encoding's primaries.
        public static func chromaticity(
            raster: VideoScopes.Raster, diagram: VideoScopes.ChromaticityChart.Diagram,
            encoding: RGBEncoding, behavior: VideoBehaviorVersion = .v1
        ) throws -> Histogram {
            let chart = VideoScopes.ChromaticityChart(raster: raster, diagram: diagram, encoding: encoding, behavior: behavior)
            let mode: Mode
            switch (behavior, diagram) {
            case (.v1, .xy), (.v2, .xy): mode = .xy
            case (.v1, .uvPrime), (.v2, .uvPrime): mode = .uvPrime
            }
            var histogram = Histogram(raster: raster, mode: mode)
            let rows = chart.rgbToXYZ.transpose
            let row0 = SIMD3<Float>(rows.columns.0)
            let row1 = SIMD3<Float>(rows.columns.1)
            let row2 = SIMD3<Float>(rows.columns.2)
            guard [row0, row1, row2].allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) else {
                throw ColorError("Chromaticity matrix coefficients must fit in Float.")
            }
            histogram.uniforms.setMatrix(.matrix(SIMD4(row0, 0), SIMD4(row1, 0), SIMD4(row2, 0)))
            return histogram
        }
    }

    // Mirrors PrismScopeUniforms, including padding to the next float4 boundary.
    fileprivate struct HistogramUniforms: Sendable {
        let size: SIMD2<UInt32>
        let mode, yCbCr: UInt32
        var laneWidth: UInt32 = 0
        var parameters: SIMD4<Float> = .zero
        var luma: SIMD4<Float> = .zero
        var row0: SIMD4<Float> = .zero
        var row1: SIMD4<Float> = .zero
        var row2: SIMD4<Float> = .zero

        mutating func setMatrix(_ stage: TransformStage) {
            if case let .matrix(a, b, c) = stage {
                (row0, row1, row2) = (a, b, c)
            }
        }
    }

    private static let waveformRowsPerThread = 8
    private static let devices = Mutex([UInt64: Task<VideoScopeKernels, any Error>]())
    private let waveformPipeline: any MTLComputePipelineState
    private let scatterPipeline: any MTLComputePipelineState
    private let falseColorPipeline: any MTLComputePipelineState

    /// Concurrent loads on the same device share one library compile and three compute pipelines.
    public static func load(device: any MTLDevice) async throws -> VideoScopeKernels {
        let task = devices.withLock { devices in
            if let task = devices[device.registryID] { return task }
            let task = Task {
                let library = try await device.makeLibrary(source: source, options: VideoUniforms.compileOptions())
                guard let waveform = library.makeFunction(name: "prismScopeWaveform"),
                    let scatter = library.makeFunction(name: "prismScopeScatter"),
                    let falseColor = library.makeFunction(name: "prismScopeFalseColor")
                else { throw ColorError("The scope library is missing a compute function.") }
                async let wavePipeline = device.makeComputePipelineState(function: waveform)
                async let pointPipeline = device.makeComputePipelineState(function: scatter)
                async let overlayPipeline = device.makeComputePipelineState(function: falseColor)
                return try await VideoScopeKernels(
                    waveformPipeline: wavePipeline, scatterPipeline: pointPipeline, falseColorPipeline: overlayPipeline)
            }
            devices[device.registryID] = task
            return task
        }
        return try await task.value
    }

    /// Allocates a histogram after validating the source frame. Clear it before the first dispatch.
    /// Choose shared storage for CPU readback after GPU completion.
    public func makeHistogramBuffer(
        for histogram: Histogram, frame: any MTLTexture, storageMode: MTLStorageMode = .private
    ) throws -> any MTLBuffer {
        try validate(frame, usage: .shaderRead)
        let device = waveformPipeline.device
        let options: MTLResourceOptions
        switch storageMode {
        case .private: options = .storageModePrivate
        case .shared: options = .storageModeShared
        default: throw ColorError("Scope counts require private or shared storage.")
        }
        guard histogram.byteCount <= device.maxBufferLength,
            let buffer = device.makeBuffer(length: histogram.byteCount, options: options)
        else { throw ColorError("Cannot allocate the scope histogram buffer.") }
        return buffer
    }

    /// Zeros exactly the raster's byte range at offset zero. Order this blit before the compute dispatch.
    public func clear(
        _ counts: any MTLBuffer, for histogram: Histogram, to encoder: any MTLBlitCommandEncoder
    ) throws {
        try validate(counts, for: histogram, device: encoder.device)
        encoder.fill(buffer: counts, range: 0..<histogram.byteCount, value: 0)
    }

    /// Accumulates one frame into tightly packed row-major UInt32 counts with a top-left origin.
    /// Texture 0 is the input, buffer 0 the counts at offset zero, and buffer 1 the uniforms.
    /// Clear before reuse for independent frames. For accumulation across frames, keep the total
    /// for each bin at or below UInt32.max and order writes and reads of the same buffer.
    /// The input texture and counts buffer must use disjoint storage.
    public func dispatch(
        _ histogram: Histogram, frame: any MTLTexture, counts: any MTLBuffer, to encoder: any MTLComputeCommandEncoder
    ) throws {
        try validate(frame, usage: .shaderRead)
        try validate(counts, for: histogram, device: encoder.device)
        let waveform = histogram.uniforms.laneWidth > 0
        let pipeline = waveform ? waveformPipeline : scatterPipeline
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(frame, index: 0)
        encoder.setBuffer(counts, offset: 0, index: 0)
        Self.bindHistogramUniforms(histogram, to: encoder)

        if waveform {
            let width = 16
            let height = min(8, pipeline.maxTotalThreadsPerThreadgroup / width)
            let rowsPerGroup = height * Self.waveformRowsPerThread
            let columns = (frame.width + width - 1) / width
            let rows = (frame.height + rowsPerGroup - 1) / rowsPerGroup
            encoder.dispatchThreadgroups(
                .init(width: columns, height: rows, depth: 1),
                threadsPerThreadgroup: .init(width: width, height: height, depth: 1))
        } else {
            Self.dispatch(width: frame.width, height: (frame.height + 3) / 4, pipeline: pipeline, to: encoder)
        }
    }

    package static func bindHistogramUniforms(_ histogram: Histogram, to encoder: any MTLComputeCommandEncoder) {
        withUnsafePointer(to: histogram.uniforms) {
            encoder.setBytes($0, length: MemoryLayout<HistogramUniforms>.size, index: 1)
        }
    }

    /// Writes opaque encoded sRGB band colors and transparent black for non-finite luminance.
    /// Texture 0 is the input and texture 1 the output. Both have the same size and use disjoint storage.
    /// Buffers 0 and 1 contain the palette and luma uniforms respectively. Input alpha is ignored.
    public func dispatchFalseColor(
        _ input: FalseColorInput, frame: any MTLTexture, output: any MTLTexture,
        behavior: VideoBehaviorVersion = .v1, to encoder: any MTLComputeCommandEncoder
    ) throws {
        try validate(frame, usage: .shaderRead)
        try validate(output, usage: .shaderWrite)
        guard frame.width == output.width, frame.height == output.height, frame !== output,
            encoder.device.registryID == falseColorPipeline.device.registryID
        else { throw ColorError("False color requires separate same-size textures and an encoder on the same device.") }

        let luma: SIMD4<Float>
        switch input {
        case .relativeLuminance: luma = .zero
        case .linearRGB(let weights):
            let xyz = SIMD3<Float>(weights)
            guard xyz.x.isFinite, xyz.y.isFinite, xyz.z.isFinite else {
                throw ColorError("False-color luma weights must fit in Float.")
            }
            luma = SIMD4(xyz, 1)
        }
        encoder.setComputePipelineState(falseColorPipeline)
        encoder.setTexture(frame, index: 0)
        encoder.setTexture(output, index: 1)
        let palette: [SIMD4<Float>]
        switch behavior {
        case .v1, .v2: palette = output.pixelFormat == .rgba16Float ? Self.halfPaletteV1 : Self.paletteV1
        }
        palette.withUnsafeBufferPointer {
            if let address = $0.baseAddress {
                encoder.setBytes(address, length: $0.count * MemoryLayout<SIMD4<Float>>.stride, index: 0)
            }
        }
        withUnsafePointer(to: luma) { encoder.setBytes($0, length: MemoryLayout<SIMD4<Float>>.size, index: 1) }
        Self.dispatch(width: frame.width, height: frame.height, pipeline: falseColorPipeline, to: encoder)
    }

    private static let paletteV1 = VideoScopes.FalseColor.bands(behavior: .v1).map { band -> SIMD4<Float> in
        let limit = band.upperLimit ?? .infinity
        let rounded = Float(limit)
        // For an exclusive Double cut, the first Float in the brighter band is its ceiling.
        return SIMD4(SIMD3<Float>(band.sRGB), Double(rounded) < limit ? rounded.nextUp : rounded)
    }

    // Prequantize the band colors to the destination precision so the texture write
    // does not choose a rounding mode. Cuts stay in Float for both output formats.
    private static let halfPaletteV1 = paletteV1.map { band in
        SIMD4(SIMD3<Float>(SIMD3<Float16>(SIMD3(band.x, band.y, band.z))), band.w)
    }

    private func validate(_ texture: any MTLTexture, usage: MTLTextureUsage) throws {
        let (pixels, overflow) = texture.width.multipliedReportingOverflow(by: texture.height)
        guard texture.device.registryID == waveformPipeline.device.registryID, texture.textureType == .type2D,
            texture.pixelFormat == .rgba16Float || texture.pixelFormat == .rgba32Float,
            texture.width > 0, texture.height > 0, !overflow, pixels <= Int(UInt32.max),
            texture.storageMode != .memoryless, !texture.isFramebufferOnly,
            texture.usage.isEmpty || texture.usage.contains(usage)
        else { throw ColorError("Scopes require a compatible 2D RGBA16F or RGBA32F texture on the scope device.") }
    }

    private func validate(_ counts: any MTLBuffer, for histogram: Histogram, device: any MTLDevice) throws {
        guard device.registryID == waveformPipeline.device.registryID, counts.device.registryID == device.registryID,
            counts.length >= histogram.byteCount
        else { throw ColorError("The scope counts buffer must fit the raster and use the scope device.") }
    }

    private static func dispatch(
        width: Int, height: Int, pipeline: any MTLComputePipelineState, to encoder: any MTLComputeCommandEncoder
    ) {
        let simdWidth = pipeline.threadExecutionWidth
        encoder.dispatchThreads(
            .init(width: width, height: height, depth: 1),
            threadsPerThreadgroup: .init(
                width: simdWidth, height: min(8, pipeline.maxTotalThreadsPerThreadgroup / simdWidth), depth: 1))
    }

    // Shared with the GPU agreement test, which reads each texel's bin before accumulation.
    package static let source = """
        #include <metal_stdlib>
        using namespace metal;

        struct PrismScopeUniforms {
            uint2 size;
            uint mode, yCbCr, laneWidth;
            float4 parameters, luma, row0, row1, row2;
        };

        enum PrismScopeMode : uint {
            lumaIRE, rgbIRE, yCbCrIRE, lumaPQ, rgbPQ, vectorscope, xy, uvPrime
        };
        constant uint scopeNoBin = 0xffffffffu;

        uint scopeAxis(float t, uint n) {
            return min(uint(t * float(n)), n - 1);
        }

        uint scopeBin(float2 point, uint2 size) {
            if (!all(point >= 0.0f && point <= 1.0f)) return scopeNoBin;
            return scopeAxis(point.y, size.y) * size.x + scopeAxis(point.x, size.x);
        }

        float3 scopeMatrix(float3 sample, constant PrismScopeUniforms& u) {
            float4 v = float4(sample, 1.0f);
            \(MetalStageEmitter.matrix(rows: ["u.row0", "u.row1", "u.row2"]))return v.xyz;
        }

        float scopePQ(float x) {
            return \(TransferFunction.pq.metalExpression(input: "x", encoding: false));
        }

        uint3 scopeWaveformRows(float3 sample, constant PrismScopeUniforms& u) {
            uint3 bins = uint3(scopeNoBin);
            if (!all(isfinite(sample))) return bins;

            bool pq = u.mode == lumaPQ || u.mode == rgbPQ;
            bool luma = u.mode == lumaIRE || u.mode == lumaPQ;
            if (!u.yCbCr && (u.mode == lumaIRE || u.mode == yCbCrIRE)) {
                sample = sample.x == sample.y && sample.y == sample.z
                    ? float3(sample.x, 0.0f, 0.0f) : scopeMatrix(sample, u);
            } else if (u.yCbCr && (u.mode == rgbIRE || pq)) {
                sample = all(sample.yz == 0.0f) ? float3(sample.x) : scopeMatrix(sample, u);
            }
            if (!all(isfinite(sample))) return bins;

            float3 values;
            if (pq) {
                float3 rgb = clamp(sample, 0.0f, 1.0f);
                if (luma && rgb.x == rgb.y && rgb.y == rgb.z) {
                    values = float3(scopePQ(rgb.x), 0.0f, 0.0f);
                } else {
                    values = float3(scopePQ(rgb.x), scopePQ(rgb.y), scopePQ(rgb.z));
                    if (luma) values = float3(dot(u.luma.xyz, values), 0.0f, 0.0f);
                }
            } else {
                values = (luma ? float3(sample.x, 0.0f, 0.0f) : sample) * 100.0f;
                if (!all(isfinite(values))) return bins;
            }
            for (uint lane = 0; lane < (luma ? 1u : 3u); ++lane) {
                float value = values[lane];
                if (value >= u.parameters.x && value <= u.parameters.y) {
                    uint row = scopeAxis((u.parameters.y - value) / u.parameters.z, u.size.y);
                    bins[lane] = row;
                }
            }
            return bins;
        }

        uint scopeWaveformColumn(uint column, uint frameWidth, constant PrismScopeUniforms& u) {
            return scopeAxis((float(column) + 0.5f) / float(frameWidth), u.laneWidth);
        }

        uint scopeWaveformBin(uint row, uint column, uint lane, constant PrismScopeUniforms& u) {
            return row * u.size.x + lane * u.laneWidth + column;
        }

        constant uint scopeTileColumns = 4;
        constant uint scopeTileRows = 32;
        constant uint scopeRowsPerThread = \(waveformRowsPerThread);

        void scopeMergeWaveformRun(
            device atomic_uint* counts, threadgroup atomic_uint* keys, threadgroup atomic_uint* totals,
            constant PrismScopeUniforms& u, uint row, uint column, uint lane, uint lanes, uint total
        ) {
            if (row == scopeNoBin) return;
            uint bin = scopeWaveformBin(row, column, lane, u);
            // Nearby bins get distinct slots within one period. The full key
            // disambiguates bins that wrap to the same slot.
            uint slot = ((row % scopeTileRows) * scopeTileColumns + column % scopeTileColumns) * lanes + lane;
            uint key = atomic_load_explicit(keys + slot, memory_order_relaxed);
            if (key == scopeNoBin && atomic_compare_exchange_weak_explicit(
                    keys + slot, &key, bin, memory_order_relaxed, memory_order_relaxed)) key = bin;
            if (key == bin)
                atomic_fetch_add_explicit(totals + slot, total, memory_order_relaxed);
            else
                atomic_fetch_add_explicit(counts + bin, total, memory_order_relaxed);
        }

        kernel void prismScopeWaveform(
            texture2d<float, access::read> frame [[texture(0)]],
            device atomic_uint* counts [[buffer(0)]],
            constant PrismScopeUniforms& u [[buffer(1)]],
            uint2 p [[thread_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint2 tile [[threads_per_threadgroup]]
        ) {
            uint threads = tile.x * tile.y;
            uint lanes = u.mode == lumaIRE || u.mode == lumaPQ ? 1u : 3u;
            threadgroup atomic_uint keys[scopeTileColumns * scopeTileRows * 3];
            threadgroup atomic_uint totals[scopeTileColumns * scopeTileRows * 3];
            uint slots = scopeTileColumns * scopeTileRows * lanes;
            for (uint slot = tid; slot < slots; slot += threads) {
                atomic_store_explicit(keys + slot, scopeNoBin, memory_order_relaxed);
                atomic_store_explicit(totals + slot, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint width = frame.get_width(), height = frame.get_height();
            p.y *= scopeRowsPerThread;
            if (p.x < width && p.y < height) {
                uint column = scopeWaveformColumn(p.x, width, u);
                float3 previousSample = frame.read(p).xyz;
                uint3 previousRows = scopeWaveformRows(previousSample, u);
                uint3 run = 1u;
                for (uint offset = 1; offset < scopeRowsPerThread && p.y + offset < height; ++offset) {
                    float3 sample = frame.read(p + uint2(0, offset)).xyz;
                    // Bit equality lets the next texel reuse the same Float evaluation.
                    if (all(as_type<uint3>(sample) == as_type<uint3>(previousSample))) {
                        run += 1u;
                        continue;
                    }
                    uint3 rows = scopeWaveformRows(sample, u);
                    for (uint lane = 0; lane < lanes; ++lane) {
                        if (rows[lane] == previousRows[lane]) {
                            ++run[lane];
                        } else {
                            scopeMergeWaveformRun(counts, keys, totals, u, previousRows[lane], column, lane, lanes, run[lane]);
                            previousRows[lane] = rows[lane];
                            run[lane] = 1u;
                        }
                    }
                    previousSample = sample;
                }
                for (uint lane = 0; lane < lanes; ++lane)
                    scopeMergeWaveformRun(counts, keys, totals, u, previousRows[lane], column, lane, lanes, run[lane]);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint slot = tid; slot < slots; slot += threads) {
                uint total = atomic_load_explicit(totals + slot, memory_order_relaxed);
                if (total > 0u) {
                    uint bin = atomic_load_explicit(keys + slot, memory_order_relaxed);
                    atomic_fetch_add_explicit(counts + bin, total, memory_order_relaxed);
                }
            }
        }

        uint scopeScatterBin(float3 sample, constant PrismScopeUniforms& u) {
            if (!all(isfinite(sample))) return scopeNoBin;

            if (u.mode == xy || u.mode == uvPrime) {
                float magnitude = max(max(abs(sample.x), abs(sample.y)), abs(sample.z));
                if (magnitude == 0.0f) return scopeNoBin;
                float3 xyz = scopeMatrix(sample / magnitude, u);
                float denominator = u.mode == xy ? (xyz.x + xyz.y + xyz.z) : (xyz.x + 15.0f * xyz.y + 3.0f * xyz.z);
                if (!(denominator > 0.0f && isfinite(denominator))) return scopeNoBin;
                float2 point = (u.mode == xy ? xyz.xy : float2(4.0f, 9.0f) * xyz.xy) / denominator;
                if (point.y >= 0.0f && point.y <= 1.0f)
                    return scopeBin(float2(point.x, 1.0f - point.y), u.size);
                return scopeNoBin;
            }

            if (!u.yCbCr) {
                sample = sample.x == sample.y && sample.y == sample.z
                    ? float3(sample.x, 0.0f, 0.0f) : scopeMatrix(sample, u);
            }
            if (!all(isfinite(sample))) return scopeNoBin;
            float2 point = 0.5f + float2(sample.y, -sample.z) * u.parameters.w;
            return scopeBin(point, u.size);
        }

        // The agreement probe reads the same mappers without accumulating the bins.
        uint3 scopeBins(float3 sample, uint column, uint frameWidth, constant PrismScopeUniforms& u) {
            if (u.laneWidth == 0u) return uint3(scopeScatterBin(sample, u), scopeNoBin, scopeNoBin);
            uint x = scopeWaveformColumn(column, frameWidth, u);
            uint3 bins = scopeWaveformRows(sample, u);
            for (uint lane = 0; lane < 3; ++lane)
                if (bins[lane] != scopeNoBin) bins[lane] = scopeWaveformBin(bins[lane], x, lane, u);
            return bins;
        }

        void scopeAddRun(device atomic_uint* counts, uint bin, uint count) {
            if (simd_all(bin == simd_broadcast_first(bin))) {
                count = simd_sum(count);
                if (!simd_is_first()) return;
            }
            if (bin != scopeNoBin) atomic_fetch_add_explicit(counts + bin, count, memory_order_relaxed);
        }

        kernel void prismScopeScatter(
            texture2d<float, access::read> frame [[texture(0)]],
            device atomic_uint* counts [[buffer(0)]],
            constant PrismScopeUniforms& u [[buffer(1)]],
            uint2 p [[thread_position_in_grid]]
        ) {
            // Combine runs along four rows locally and combine unanimous SIMD
            // groups before a global add. Flat areas can otherwise share one bin.
            uint height = frame.get_height();
            p.y *= 4;
            uint previous = scopeScatterBin(frame.read(p).xyz, u);
            uint run = 1;
            for (uint row = 1; row < 4 && p.y + row < height; ++row) {
                uint bin = scopeScatterBin(frame.read(p + uint2(0, row)).xyz, u);
                if (bin == previous) {
                    ++run;
                } else {
                    scopeAddRun(counts, previous, run);
                    previous = bin;
                    run = 1;
                }
            }
            scopeAddRun(counts, previous, run);
        }

        kernel void prismScopeFalseColor(
            texture2d<float, access::read> frame [[texture(0)]],
            texture2d<float, access::write> output [[texture(1)]],
            constant float4* palette [[buffer(0)]],
            constant float4& luma [[buffer(1)]],
            uint2 p [[thread_position_in_grid]]
        ) {
            float3 sample = frame.read(p).xyz;
            float value = luma.w == 0.0f ? sample.x : dot(sample, luma.xyz);
            if (!isfinite(value)) {
                output.write(float4(0.0f), p);
                return;
            }
            uint band = 0;
            // Check the sign and magnitude bits so the smallest positive Float
            // still enters the positive bands on hardware that flushes the comparison.
            if (as_type<int>(value) > 0) {
                for (band = 1; band < 7; ++band) {
                    if (value < palette[band].w) break;
                }
            }
            output.write(float4(palette[band].xyz, 1.0f), p);
        }
        """
}
