import Metal
import PrismColorCore
import Synchronization

/// Measures straight BT.2020 RGB in the first three lanes of an RGBA16F or RGBA32F texture.
/// Load once per Metal device. Texture coordinates have a top-left origin and alpha is ignored.
public struct LightLevelKernels: @unchecked Sendable {
    public struct FrameStatistics: Sendable {
        public let maxLightLevel: Double
        /// Sum of the per-pixel channel maxima in cd/m², within the frame average's relative budget.
        public let sumLightLevel: Double
        public let averageLightLevel: Double
        public let luminanceHistogram: [Int]
        /// The CPU reference's ceiling and saturation for this frame.
        public let contentLightLevel: ContentLightLevel
    }

    /// Rounding up and saturating commute with taking the maximum, so these fields can be
    /// accumulated after converting to the reference's 16-bit metadata codes.
    public struct ClipAccumulator: Sendable {
        public private(set) var contentLightLevel = ContentLightLevel(maxContentLightLevel: 0, maxFrameAverageLightLevel: 0)

        public init() {}

        public mutating func append(_ frame: FrameStatistics) {
            contentLightLevel.maxContentLightLevel = max(
                contentLightLevel.maxContentLightLevel, frame.contentLightLevel.maxContentLightLevel)
            contentLightLevel.maxFrameAverageLightLevel = max(
                contentLightLevel.maxFrameAverageLightLevel, frame.contentLightLevel.maxFrameAverageLightLevel)
        }
    }

    /// Maximum relative frame-average error against the Double row-major reference.
    public static let displayLinearAverageRelativeBudget = 5e-6
    public static let pqAverageRelativeBudget = 1e-3

    /// The result buffer has one GPU writer and is read only after that dispatch completes.
    public struct Readback: @unchecked Sendable {
        fileprivate let buffer: any MTLBuffer
        fileprivate let frame: any MTLTexture
        fileprivate let region: MTLRegion
        fileprivate let input: LightLevelAnalysis.Input
        fileprivate let partialCount: Int
        fileprivate let candidateOffset: Int
        fileprivate let rowBytes: Int
        fileprivate let lanes: Int

        /// Call after the command buffer containing the analysis completes, while the active pixels
        /// still hold the analyzed frame. A CPU reference pass can read those pixels on the same queue.
        public nonisolated(nonsending) func read(after command: any MTLCommandBuffer) async throws -> FrameStatistics {
            guard command.device.registryID == frame.device.registryID, command.status == .completed else {
                throw command.error ?? ColorError("Light-level readback requires a completed command buffer on the analysis device.")
            }
            let words = buffer.contents().assumingMemoryBound(to: UInt32.self)
            let peak = Self.linear(Double(Float(bitPattern: words[0])), input: input)
            let candidateCount = Int(words[1])
            let count = Double(region.size.width * region.size.height)
            let partials = buffer.contents().advanced(by: LightLevelKernels.headerBytes)
                .assumingMemoryBound(to: SIMD2<Float>.self)
            var lowerSum = 0.0, upperSum = 0.0
            for i in 0..<partialCount {
                lowerSum += Double(partials[i].x)
                upperSum += Double(partials[i].y)
            }

            // Each SIMD partial has four samples per lane and at most 64 lanes. Even
            // a serial lane reduction uses at most lanes + 2 Float adds on any path.
            // Allow two operations for the PQ table's Float rounding and interpolation.
            // Bound both Double folds (pixels and partials), the divisions and the Float
            // rounding by gamma(n) = n*u / (1 - n*u). The linear bound stays below 5e-6.
            let roundoff = Double(lanes + LightLevelKernels.rowsPerThread) * Double(Float.ulpOfOne) / 2 +
                (count + Double(partialCount) + 4) * Double.ulpOfOne / 2
            let allowance = roundoff / (1 - roundoff)
            // Allow for Float flush-to-zero separately. With a peak >= 1e-20 and
            // count <= UInt32.max, this contributes less than 1.1e-8 relative error.
            let flushAllowance = 2 * Double(Float.leastNormalMagnitude)
            let lower = max(0, lowerSum / count / (1 + allowance) - flushAllowance)
            let upper = upperSum / count / (1 - allowance) + flushAllowance
            let average = (lowerSum + upperSum) / (2 * count)
            let maxCLL = Self.code(peak)
            let minFALL = Self.code(min(lower, Double(maxCLL)))
            // An integer ceiling of the peak times the pixel count is exact in Double
            // for an unsaturated peak code and bounds every step of the CPU fold.
            let maxFALL = Self.code(min(upper, Double(maxCLL)))
            let justifiedPQAverage = input == .displayLinear || average == 0 ||
                max(average - lower, upper - average) <= lower * LightLevelKernels.pqAverageRelativeBudget
            if candidateCount > LightLevelKernels.candidateCapacity || !upper.isFinite ||
                (peak > 0 && (peak < 1e-20 || average == 0)) || minFALL != maxFALL || !justifiedPQAverage {
                return try await reference(on: command.commandQueue)
            }

            var histogram = [Int](repeating: 0, count: LightLevelKernels.binCount)
            for shard in 0..<LightLevelKernels.shardCount {
                let bins = words + LightLevelKernels.headerWords + shard * histogram.count
                for bin in histogram.indices { histogram[bin] += Int(bins[bin]) }
            }
            if candidateCount > 0 {
                let candidates = buffer.contents().advanced(by: candidateOffset).assumingMemoryBound(to: SIMD4<Float>.self)
                let raster = try VideoScopes.Raster(width: histogram.count, height: 1)
                let weights = ZoneMasks.rec2020Luminance
                for i in 0..<candidateCount {
                    let rgb = candidates[i]
                    let r = Self.linear(Double(rgb.x), input: input)
                    let g = Self.linear(Double(rgb.y), input: input)
                    let b = Self.linear(Double(rgb.z), input: input)
                    let y = (weights.x * r + weights.y * g) + weights.z * b
                    if let bin = raster.bin(at: SIMD2(y / LightLevelAnalysis.histogramPeakLuminance, 0)) {
                        histogram[bin.x] += 1
                    }
                }
            }
            return FrameStatistics(maxLightLevel: peak, sumLightLevel: average * count, averageLightLevel: average,
                                   luminanceHistogram: histogram,
                                   contentLightLevel: .init(maxContentLightLevel: maxCLL, maxFrameAverageLightLevel: maxFALL))
        }

        private static func linear(_ nonnegative: Double, input: LightLevelAnalysis.Input) -> Double {
            switch input {
            case .displayLinear: nonnegative
            case .pq: TransferFunction.pq.decode(nonnegative)
            }
        }

        private static func code(_ value: Double) -> UInt16 {
            UInt16(min(value.rounded(.up), Double(UInt16.max)))
        }

        private func reference(on queue: any MTLCommandQueue) async throws -> FrameStatistics {
            let size = region.size
            guard let pixels = frame.device.makeBuffer(length: rowBytes * size.height, options: .storageModeShared),
                let command = queue.makeCommandBuffer(), let blit = command.makeBlitCommandEncoder()
            else { throw ColorError("Cannot stage a light-level frame for reference readback.") }
            blit.copy(from: frame, sourceSlice: 0, sourceLevel: 0, sourceOrigin: region.origin, sourceSize: size,
                      to: pixels, destinationOffset: 0, destinationBytesPerRow: rowBytes, destinationBytesPerImage: 0)
            blit.endEncoding()
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
                command.addCompletedHandler {
                    if $0.status == .completed {
                        continuation.resume()
                    } else {
                        continuation.resume(throwing: $0.error ?? ColorError("Light-level reference readback failed."))
                    }
                }
                command.commit()
            }

            let reference: LightLevelAnalysis.FrameStatistics
            if frame.pixelFormat == .rgba16Float {
                reference = try analyze(pixels, as: Float16.self)
            } else {
                reference = try analyze(pixels, as: Float.self)
            }
            var clip = LightLevelAnalysis.ClipAccumulator()
            clip.append(reference)
            return FrameStatistics(maxLightLevel: reference.maxLightLevel,
                                   sumLightLevel: reference.averageLightLevel * Double(size.width * size.height),
                                   averageLightLevel: reference.averageLightLevel,
                                   luminanceHistogram: reference.luminanceHistogram, contentLightLevel: clip.contentLightLevel)
        }

        private func analyze<Scalar: BinaryFloatingPoint & SIMDScalar>(
            _ buffer: any MTLBuffer, as: Scalar.Type
        ) throws -> LightLevelAnalysis.FrameStatistics {
            let size = region.size
            let samples = Array<SIMD3<Scalar>>(unsafeUninitializedCapacity: size.width * size.height) { output, count in
                for y in 0..<size.height {
                    let row = buffer.contents().advanced(by: y * rowBytes).assumingMemoryBound(to: SIMD4<Scalar>.self)
                    for x in 0..<size.width {
                        let rgb = row[x]
                        output.initializeElement(at: y * size.width + x, to: SIMD3(rgb.x, rgb.y, rgb.z))
                    }
                }
                count = size.width * size.height
            }
            return try LightLevelAnalysis.analyzeFrame(samples, width: size.width, height: size.height, input: input)
        }
    }

    private struct Uniforms {
        let origin, size: SIMD2<UInt32>
        let mode: UInt32
    }

    private static let devices = Mutex([UInt64: Task<LightLevelKernels, any Error>]())
    private static let binCount = LightLevelAnalysis.histogramBinCount
    private static let shardCount = 16
    private static let headerWords = 4
    private static let headerBytes = (headerWords + shardCount * binCount) * MemoryLayout<UInt32>.stride
    private static let candidateCapacity = 32_768
    private static let rowsPerThread = 4
    private static let pqIntervals = 16_384
    private static let halfOne = Float16(1).bitPattern

    private let pipeline: any MTLComputePipelineState
    // The tables are initialized at load and bound read-only on dispatch.
    private let pqTable: any MTLBuffer
    private let pqHalfTable: any MTLBuffer

    /// Concurrent loads share the fixed shader and its Double-reference PQ tables.
    public static func load(device: any MTLDevice) async throws -> LightLevelKernels {
        let task = devices.withLock { devices in
            if let task = devices[device.registryID] { return task }
            let task = Task {
                let library = try await device.makeLibrary(source: source, options: VideoUniforms.compileOptions())
                guard let function = library.makeFunction(name: "prismAnalyzeLightLevels") else {
                    throw ColorError("The light-level library is missing its compute function.")
                }
                let pipeline = try await device.makeComputePipelineState(function: function)
                guard (1...64).contains(pipeline.threadExecutionWidth),
                    let pqTable = makeTable(pqSegments(), device: device),
                    let pqHalfTable = makeTable((0...halfOne).map { Float(TransferFunction.pq.decode(Double(Float16(bitPattern: $0)))) },
                                                device: device)
                else {
                    throw ColorError("Cannot prepare the light-level PQ table or SIMD layout.")
                }
                return LightLevelKernels(pipeline: pipeline, pqTable: pqTable, pqHalfTable: pqHalfTable)
            }
            devices[device.registryID] = task
            return task
        }
        return try await task.value
    }

    private static func makeTable<T>(_ values: [T], device: any MTLDevice) -> (any MTLBuffer)? {
        values.withUnsafeBytes { data in
            data.baseAddress.flatMap { device.makeBuffer(bytes: $0, length: data.count, options: .storageModeShared) }
        }
    }

    private static func pqSegments() -> [SIMD4<Float>] {
        let values = (0...pqIntervals).map { TransferFunction.pq.decode(Double($0) / Double(pqIntervals)) }
        // Convexity bounds each segment below by extending the preceding secant and
        // above by interpolating its endpoints. For p=1/m2, q=1/m1, v=x^p,
        // h=v-c1, d=c2-c3*v and a=c2-c3*c1, the sign of the positive branch's second
        // derivative is the sign of p*v*((q-1)*a+2*c3*h)+(p-1)*d*h. This quadratic
        // has minimum >0.09 for v in [c1, 1]. The derivative joins zero at black.
        return values.indices.map { i in
            let y = values[i]
            let lower = i == 0 ? 0 : y - values[i - 1]
            let upper = i == pqIntervals ? 0 : values[i + 1] - y
            return SIMD4(Float(y), Float(lower), Float(upper), 0)
        }
    }

    /// Encodes an independent measurement of level zero with identity RGB swizzles.
    /// Use PQ for range-decoded PQ codes. Supply only the active picture, including its black pixels.
    public func encode(
        frame: any MTLTexture, activeRect: MTLRegion, input: LightLevelAnalysis.Input = .displayLinear,
        to encoder: any MTLComputeCommandEncoder
    ) throws -> Readback {
        let device = pipeline.device
        let origin = activeRect.origin, size = activeRect.size
        let swizzle = frame.swizzle
        let (count, overflow) = size.width.multipliedReportingOverflow(by: size.height)
        guard frame.device.registryID == device.registryID, encoder.device.registryID == device.registryID,
            frame.textureType == .type2D, frame.pixelFormat == .rgba16Float || frame.pixelFormat == .rgba32Float,
            swizzle.red == .red, swizzle.green == .green, swizzle.blue == .blue,
            frame.storageMode != .memoryless, !frame.isFramebufferOnly, frame.usage.isEmpty || frame.usage.contains(.shaderRead),
            origin.z == 0, size.depth == 1, origin.x >= 0, origin.y >= 0, size.width > 0, size.height > 0,
            origin.x <= frame.width, origin.y <= frame.height,
            size.width <= frame.width - origin.x, size.height <= frame.height - origin.y,
            UInt32(exactly: frame.width) != nil, UInt32(exactly: frame.height) != nil,
            !overflow, count <= Int(UInt32.max)
        else { throw ColorError("Light-level analysis requires a nonempty active rectangle in a readable 2D RGBA16F or RGBA32F texture on the analysis device.") }

        let simdWidth = pipeline.threadExecutionWidth
        let simdGroups = min(8, pipeline.maxTotalThreadsPerThreadgroup / simdWidth)
        let tileRows = simdGroups * Self.rowsPerThread
        let groups = MTLSize(width: (size.width + simdWidth - 1) / simdWidth, height: (size.height + tileRows - 1) / tileRows, depth: 1)
        let partialCount = groups.width * groups.height * simdGroups
        let partialEnd = Self.headerBytes + partialCount * MemoryLayout<SIMD2<Float>>.stride
        let candidateOffset = (partialEnd + 15) & ~15
        let bytes = candidateOffset + min(Self.candidateCapacity, count) * MemoryLayout<SIMD4<Float>>.stride
        let rowBytes = (size.width * (frame.pixelFormat == .rgba16Float ? 8 : 16) + 255) & ~255
        let (referenceBytes, referenceOverflow) = rowBytes.multipliedReportingOverflow(by: size.height)
        guard !referenceOverflow, referenceBytes <= device.maxBufferLength, bytes <= device.maxBufferLength,
            let buffer = device.makeBuffer(length: bytes, options: .storageModeShared)
        else { throw ColorError("The active rectangle or light-level result exceeds the analysis buffer limits.") }

        buffer.contents().initializeMemory(as: UInt32.self, repeating: 0, count: Self.headerBytes / MemoryLayout<UInt32>.stride)
        let mode: UInt32 = input == .displayLinear ? 0 : (frame.pixelFormat == .rgba16Float ? 1 : 2)
        let uniforms = Uniforms(
            origin: SIMD2(UInt32(origin.x), UInt32(origin.y)), size: SIMD2(UInt32(size.width), UInt32(size.height)),
            mode: mode)
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(frame, index: 0)
        encoder.setBuffer(buffer, offset: 0, index: 0)
        encoder.setBuffer(buffer, offset: Self.headerBytes, index: 1)
        encoder.setBuffer(buffer, offset: candidateOffset, index: 2)
        encoder.setBuffer(mode == 1 ? pqHalfTable : pqTable, offset: 0, index: 3)
        withUnsafePointer(to: uniforms) { encoder.setBytes($0, length: MemoryLayout<Uniforms>.size, index: 4) }
        encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: .init(width: simdWidth, height: simdGroups, depth: 1))
        return Readback(buffer: buffer, frame: frame, region: activeRect, input: input, partialCount: partialCount,
                        candidateOffset: candidateOffset, rowBytes: rowBytes, lanes: simdWidth)
    }

    private static let source = """
        #include <metal_stdlib>
        using namespace metal;

        constant uint binCount = \(binCount), shardCount = \(shardCount), headerWords = \(headerWords);
        constant uint rowsPerThread = \(rowsPerThread), candidateCapacity = \(candidateCapacity);
        constant float pqIntervals = \(pqIntervals).0f;
        constant uint noBin = binCount, uncertain = binCount + 1;
        enum LightLevelMode : uint { displayLinear, pqHalf, pqFloat };

        struct PrismLightLevelUniforms {
            uint2 origin, size;
            uint mode;
        };

        float2 pqBounds(float code, device const float4* segments) {
            float position = code * pqIntervals;
            uint index = uint(position);
            float4 segment = segments[index];
            return fma(float2(position - float(index)), segment.yz, segment.xx);
        }

        float binCoordinate(float3 rgb) {
            const float3 weights = float3(\(Float(ZoneMasks.rec2020Luminance.x))f, \(Float(ZoneMasks.rec2020Luminance.y))f,
                                          \(Float(ZoneMasks.rec2020Luminance.z))f);
            float3 terms = weights * rgb;
            return ((terms.x + terms.y) + terms.z) * \(Float(Double(binCount) / LightLevelAnalysis.histogramPeakLuminance))f;
        }

        uint lightBin(float low, float high) {
            // At bin coordinates <= 1025, even including the PQ interpolation,
            // there are at most eight relative Float roundings on a positive path.
            // The 0.001-bin guard covers them and the reference's Double arithmetic.
            const float guardBand = 0.001f;
            if (low > float(binCount) + guardBand) return noBin;
            uint first = uint(max(0.0f, low - guardBand));
            if (high >= float(first + 1) - guardBand || high >= float(binCount) - guardBand)
                return uncertain;
            return first;
        }

        kernel void prismAnalyzeLightLevels(
            texture2d<float, access::read> frame [[texture(0)]],
            device atomic_uint* header [[buffer(0)]],
            device float2* partials [[buffer(1)]],
            device float4* candidates [[buffer(2)]],
            device const float* pqTable [[buffer(3)]],
            constant PrismLightLevelUniforms& u [[buffer(4)]],
            uint2 group [[threadgroup_position_in_grid]],
            uint2 grid [[threadgroups_per_grid]],
            uint2 tile [[threads_per_threadgroup]],
            uint2 local [[thread_position_in_threadgroup]],
            uint tid [[thread_index_in_threadgroup]],
            uint simdIndex [[simdgroup_index_in_threadgroup]]
        ) {
            threadgroup atomic_uint histogram[binCount];
            const uint threads = tile.x * tile.y;
            const uint groupIndex = group.y * grid.x + group.x;
            for (uint i = tid; i < binCount; i += threads)
                atomic_store_explicit(histogram + i, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint2 p = uint2(group.x * tile.x + local.x, group.y * tile.y * rowsPerThread + local.y);
            uint peak = 0u;
            float2 sums = 0.0f;
            for (uint row = 0; row < rowsPerThread; ++row, p.y += tile.y) {
                uint bin = noBin;
                float3 rgb = 0.0f;
                if (all(p < u.size)) {
                    uint3 bits = as_type<uint3>(frame.read(p + u.origin).xyz);
                    bits = select(uint3(0u), bits, bits < 0x7f800000u);
                    if (u.mode != displayLinear) bits = min(bits, uint3(0x3f800000u));
                    rgb = as_type<float3>(bits);
                    uint samplePeak = max(max(bits.x, bits.y), bits.z);
                    peak = max(peak, samplePeak);
                    if (u.mode == pqFloat) {
                        device const float4* segments = reinterpret_cast<device const float4*>(pqTable);
                        float2 red = pqBounds(rgb.x, segments);
                        float2 green = pqBounds(rgb.y, segments);
                        float2 blue = pqBounds(rgb.z, segments);
                        float3 low = float3(red.x, green.x, blue.x), high = float3(red.y, green.y, blue.y);
                        sums += float2(max(max(low.x, low.y), low.z), max(max(high.x, high.y), high.z));
                        bin = lightBin(binCoordinate(low), binCoordinate(high));
                    } else {
                        float3 linear = rgb;
                        float maximum = as_type<float>(samplePeak);
                        if (u.mode == pqHalf) {
                            ushort3 index = as_type<ushort3>(half3(rgb));
                            linear = float3(pqTable[index.x], pqTable[index.y], pqTable[index.z]);
                            maximum = max(max(linear.x, linear.y), linear.z);
                        }
                        sums.x += maximum;
                        float coordinate = binCoordinate(linear);
                        bin = lightBin(coordinate, coordinate);
                    }
                }
                if (simd_any(bin == uncertain)) {
                    uint record = uint(bin == uncertain);
                    uint offset = simd_prefix_exclusive_sum(record);
                    uint total = simd_sum(record);
                    uint base = simd_is_first() ? atomic_fetch_add_explicit(header + 1, total, memory_order_relaxed) : 0u;
                    base = simd_broadcast_first(base);
                    if (record && base + offset < candidateCapacity)
                        candidates[base + offset] = float4(rgb, 0.0f);
                }
                if (simd_all(bin == simd_broadcast_first(bin))) {
                    if (simd_is_first() && bin < binCount)
                        atomic_fetch_add_explicit(histogram + bin, tile.x, memory_order_relaxed);
                } else if (bin < binCount) {
                    atomic_fetch_add_explicit(histogram + bin, 1u, memory_order_relaxed);
                }
            }
            if (u.mode != pqFloat) sums.y = sums.x;
            uint simdPeak = simd_max(peak);
            float2 simdSum = float2(simd_sum(sums.x), simd_sum(sums.y));
            if (simd_is_first()) {
                atomic_fetch_max_explicit(header, simdPeak, memory_order_relaxed);
                partials[groupIndex * tile.y + simdIndex] = simdSum;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            device atomic_uint* counts = header + headerWords + (groupIndex % shardCount) * binCount;
            for (uint i = tid; i < binCount; i += threads) {
                uint count = atomic_load_explicit(histogram + i, memory_order_relaxed);
                if (count) atomic_fetch_add_explicit(counts + i, count, memory_order_relaxed);
            }
        }
        """
}
