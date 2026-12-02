import Foundation
import Metal
import PrismColorCore

/// The source fetch parameters a video kernel reads at run time. 32 bytes; mirrored by `PrismVideoSource`
/// in `VideoUniforms.mslSource`.
public struct VideoSourceUniforms: Sendable, Equatable {
    /// 0 bi-planar Y′CbCr, 1 interleaved A Y′ Cb Cr, 2 interleaved RGBA, 3 packed 4:2:2 Y′CbCr (`VideoPlaneLayout`).
    public var layout: UInt32 = 0
    /// 0 4:4:4, 1 4:2:2, 2 4:2:0 (`VideoChromaSampling`).
    public var chroma: UInt32 = 0
    /// 1 when the frame carries alpha; 0 delivers alpha 1.
    public var hasAlpha: UInt32 = 0
    /// The uber kernel's count of leading stages that decode the signal (`signalStages()`) and run before
    /// the alpha policy. The fused kernel ignores it.
    public var signalStageCount: UInt32 = 0
    /// The chroma texel origin relative to the luma origin, in luma texels.
    public var chromaOffset: SIMD2<Float> = .zero
    /// Frame size in luma texels.
    public var size: SIMD2<UInt32> = .zero

    public init() {}

    public init(_ descriptor: VideoSourceDescriptor, behavior: VideoBehaviorVersion = .v1) {
        switch descriptor.layout {
        case .biPlanarYCbCr: layout = 0
        case .interleavedAYCbCr: layout = 1
        case .interleavedRGBA: layout = 2
        case .packedYCbCr422: layout = 3
        }
        switch descriptor.chroma {
        case .yuv444: chroma = 0
        case .yuv422: chroma = 1
        case .yuv420: chroma = 2
        }
        hasAlpha = descriptor.hasAlpha ? 1 : 0
        chromaOffset = SIMD2<Float>(descriptor.chromaOffset(behavior: behavior))
        size = SIMD2(UInt32(descriptor.width), UInt32(descriptor.height))
    }
}

/// One uber-kernel stage. 64 bytes; mirrored by `PrismVideoStage`. The uber kernel assigns the meaning of
/// `kind`, `function` and the parameter rows.
public struct VideoUniformStage: Sendable, Equatable {
    public var kind: UInt32 = 0
    public var channel: UInt32 = 0
    public var function: UInt32 = 0
    public var flags: UInt32 = 0
    /// Matrix rows dotted with `(v.xyz, 1)`, or a stage's parameters.
    public var row0: SIMD4<Float> = .zero
    public var row1: SIMD4<Float> = .zero
    public var row2: SIMD4<Float> = .zero

    public init() {}
}

/// Run-time parameters for video kernels: the source fetch, alpha handling and, for the uber kernel, the
/// stage list. Pass it with `setBytes` (2,096 bytes). Mirrored by `PrismVideoUniforms` in `mslSource`;
/// `VideoUniformsTests` checks every offset against the Metal compiler's layout.
public struct VideoUniforms: Sendable {
    public static let maximumStages = 32

    public var source = VideoSourceUniforms()
    public var stageCount: UInt32 = 0
    /// 0 straight, 1 associated linear, 2 associated emissive (`AlphaPolicy`).
    public var alphaMode: UInt32 = 0
    /// The emissive threshold: alpha at or below it is treated as full-coverage light.
    public var alphaThreshold: Float = 0
    /// The plan's output channel count.
    public var outputs: UInt32 = 0
    public var stages = InlineArray<32, VideoUniformStage>(repeating: VideoUniformStage())

    public init() {}

    public init(source: VideoSourceUniforms, alpha: AlphaPolicy) {
        self.source = source
        switch alpha {
        case .straight: alphaMode = 0
        case .associatedLinear: alphaMode = 1
        case .associatedEmissive(let threshold):
            alphaMode = 2
            alphaThreshold = threshold
        }
    }

    /// The Metal declarations of the uniform structs.
    public static let mslSource = """
        struct PrismVideoSource {
            uint layout;
            uint chroma;
            uint hasAlpha;
            uint signalStageCount;
            float2 chromaOffset;
            uint2 size;
        };
        struct PrismVideoStage {
            uint kind;
            uint channel;
            uint function;
            uint flags;
            float4 row0;
            float4 row1;
            float4 row2;
        };
        struct PrismVideoUniforms {
            PrismVideoSource source;
            uint stageCount;
            uint alphaMode;
            float alphaThreshold;
            uint outputs;
            PrismVideoStage stages[32];
        };

        """

    /// Compile options for every video kernel: safe math, so infinities, NaN and denormals keep IEEE behavior,
    /// with Metal's fast floating-point functions. `VideoUniformsTests.videoTransfersOnDevice` holds every video
    /// transfer function to its CPU `Double` reference under these options. The ICC display kernels keep the
    /// default options.
    public static func compileOptions() -> MTLCompileOptions {
        let options = MTLCompileOptions()
        options.mathMode = .safe
        options.mathFloatingPointFunctions = .fast
        return options
    }
}
