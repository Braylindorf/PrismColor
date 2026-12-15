import Foundation
import Metal
import PrismColorCore

/// Device-independent Metal source and host data. Compilation creates no GPU objects.
public struct MetalProgram: Sendable {
    public let source: String
    public let grid: Int
    public let table: [SIMD4<UInt16>]
    public let coefficients: [Float]
    public let outputs: Int

    public init(_ plan: TransformPlan) throws {
        try self.init(plan, behavior: .v1)
    }

    /// Selects the sampled curve NaN policy. Use safe math for v2, as in `VideoUniforms.compileOptions()`.
    public init(_ plan: TransformPlan, behavior: VideoBehaviorVersion) throws {
        guard plan.inputs <= 4, plan.outputs <= 4 else {
            throw ColorError("Metal packed samples support at most four channels.")
        }
        var code = ""
        var emitter = MetalStageEmitter(behavior: behavior)
        for stage in plan.stages { code += try emitter.emit(stage) }
        grid = max(1, emitter.grid)
        table = emitter.table.isEmpty ? [.zero] : emitter.table
        coefficients = emitter.coefficients.isEmpty ? [0] : emitter.coefficients
        outputs = plan.outputs
        statements = code
        source = Self.template.replacingOccurrences(of: "/* stages */", with: code)
    }

    /// The plan's stage statements, as `MetalStageEmitter` produced them.
    public let statements: String

    /// The helper functions the stage statements may call, for a kernel that embeds `function(named:)`.
    public static let helperSource: String = {
        let start = template.range(of: "inline float3 lookupInk")!.lowerBound
        let end = template.range(of: "inline float4 applyStages")!.lowerBound
        return String(template[start..<end])
    }()

    /// The plan as one inline MSL function, `float4 name(float4 v, texture3d<float> table,
    /// device const float* curves)`, for apps to include in their own kernels beside `helperSource`.
    /// Bind `table` and `coefficients` (as `curves`) the way `MetalResources.bindTables` does.
    public func function(named name: String) -> String {
        "inline float4 \(name)(float4 v, texture3d<float> table, device const float* curves) {\n"
            + "    float4 original = v;\n    " + statements + "\n    return v;\n}\n"
    }

    private static let template = """
        #include <metal_stdlib>
        using namespace metal;
        inline float3 lookupInk(float4 ink, texture3d<float> table) {
            constexpr sampler linearSampler(filter::linear, address::clamp_to_edge);
            float n = table.get_width();
            float4 p = saturate(ink) * (n - 1);
            float k = min(floor(p.w), n - 2);
            float3 uv = float3((p.xy + .5f) / n, (p.z + .5f + n*k) / (n*n));
            float3 lo = table.sample(linearSampler, uv).rgb;
            uv.z += 1.f/n;
            return mix(lo, table.sample(linearSampler, uv).rgb, p.w - k);
        }
        inline float4 applyStages(float4 v, texture3d<float> table, device const float* curves) {
            float4 original = v;
            /* stages */
            return v;
        }
        kernel void convertSamples(device const float4* input [[buffer(1)]], device float4* output [[buffer(2)]],
                                   texture3d<float> table [[texture(2)]], device const float* curves [[buffer(0)]],
                                   uint i [[thread_position_in_grid]]) {
            output[i] = applyStages(input[i],table,curves);
        }
        kernel void cmykDisplay(texture2d<float, access::read> inks [[texture(0)]],
                                texture2d<float, access::read> coverage [[texture(1)]],
                                texture3d<float> table [[texture(2)]],
                                texture2d<float, access::write> output [[texture(3)]],
                                device const float* curves [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
            float a = coverage.read(p).r;
            float3 rgb = a > 0 ? applyStages(inks.read(p)/a, table, curves).xyz * a : float3(0);
            output.write(float4(rgb, a), p);
        }
        """
}

/// A program's host data on a device: the ink table texture and the `curves` coefficient buffer. Creating it
/// compiles nothing, so a kernel whose pipeline comes from `PipelineCache` binds these without waiting.
public final class MetalTables {
    public enum UpdateError: Error, Equatable, Sendable {
        case coefficientCountMismatch(expected: Int, actual: Int)
        case tableGridMismatch(expected: Int, actual: Int)
        case kernelSourceMismatch
    }

    public let table: any MTLTexture
    public let coefficients: any MTLBuffer
    private let source: String
    private let coefficientCount: Int
    private let grid: Int

    public init(_ program: MetalProgram, device: any MTLDevice) throws {
        let d = MTLTextureDescriptor()
        d.textureType = .type3D
        d.pixelFormat = .rgba16Unorm
        d.storageMode = .shared
        d.usage = .shaderRead
        d.width = program.grid
        d.height = program.grid
        d.depth = program.grid * program.grid
        guard let texture = device.makeTexture(descriptor: d),
            let buffer = program.coefficients.withUnsafeBytes({
                device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
            })
        else {
            throw ColorError("Cannot allocate Metal transform resources.")
        }
        Self.uploadInkTable(from: program, to: texture)
        table = texture
        coefficients = buffer
        source = program.source
        coefficientCount = program.coefficients.count
        grid = program.grid
    }

    /// Whether `program` and the program these tables are created for have identical MSL and table layout.
    /// Compares the coefficient count and grid in constant time, then compares the source text. Pipeline
    /// reuse also requires the same function, compile options and device. For a kernel that embeds the
    /// program (such as `FusedVideoKernel`), also compare the enclosing kernel's source or cache key.
    public func sharesKernel(with program: MetalProgram) -> Bool {
        incompatibility(with: program) == nil
    }

    /// Copies coefficients and any ink table into the existing shared resources. A layout or source
    /// mismatch throws before either resource is written.
    ///
    /// The caller serializes updates and ensures that all command buffers using these tables finish before
    /// updating them. Finish the update before submitting new GPU reads. For frames in flight, allocate one
    /// `MetalTables` per slot (for example, three), and make a slot available only after the last command
    /// buffer that uses it completes, using a completion handler or a semaphore signaled by that handler.
    public func update(from program: MetalProgram) throws(UpdateError) {
        if let error = incompatibility(with: program) { throw error }
        program.coefficients.withUnsafeBytes {
            coefficients.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
        }
        if grid > 1 { Self.uploadInkTable(from: program, to: table) }
    }

    private func incompatibility(with program: MetalProgram) -> UpdateError? {
        guard program.coefficients.count == coefficientCount else {
            return .coefficientCountMismatch(expected: coefficientCount, actual: program.coefficients.count)
        }
        guard program.grid == grid else { return .tableGridMismatch(expected: grid, actual: program.grid) }
        guard program.source == source else { return .kernelSourceMismatch }
        return nil
    }

    private static func uploadInkTable(from program: MetalProgram, to texture: any MTLTexture) {
        let grid = program.grid
        let bytesPerRow = grid * MemoryLayout<SIMD4<UInt16>>.stride
        program.table.withUnsafeBytes {
            texture.replace(
                region: MTLRegionMake3D(0, 0, 0, grid, grid, grid * grid), mipmapLevel: 0, slice: 0,
                withBytes: $0.baseAddress!, bytesPerRow: bytesPerRow, bytesPerImage: grid * bytesPerRow)
        }
    }

    /// Bind the coefficients at buffer 0 and the table at texture 2.
    public func bind(to encoder: any MTLComputeCommandEncoder) {
        encoder.setBuffer(coefficients, offset: 0, index: 0)
        encoder.setTexture(table, index: 2)
    }
}

public final class MetalResources {
    public let tables: MetalTables
    public var table: any MTLTexture { tables.table }
    public var coefficients: any MTLBuffer { tables.coefficients }
    public let samples: any MTLComputePipelineState
    public let display: any MTLComputePipelineState

    /// Compile `program` for `device`. Video plans pass `VideoUniforms.compileOptions()`; nil keeps Metal's
    /// default options, which the ICC display kernels use.
    public init(_ program: MetalProgram, device: any MTLDevice, options: MTLCompileOptions? = nil) throws {
        tables = try MetalTables(program, device: device)
        let library = try device.makeLibrary(source: program.source, options: options)
        func pipeline(_ name: String) throws -> any MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw ColorError("Missing Metal function \(name).")
            }
            return try device.makeComputePipelineState(function: function)
        }
        samples = try pipeline("convertSamples")
        display = try pipeline("cmykDisplay")
    }

    public func bindTables(to encoder: any MTLComputeCommandEncoder) { tables.bind(to: encoder) }
}
