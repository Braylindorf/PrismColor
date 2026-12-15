import Foundation

/// How a decoded frame's components are arranged in planes.
public enum VideoPlaneLayout: Hashable, Sendable {
    /// Plane 0 holds Y′ at frame resolution; plane 1 interleaves Cb, Cr at the chroma resolution.
    case biPlanarYCbCr
    /// One plane with A, Y′, Cb, Cr per pixel, in that order (CoreVideo `4444AYpCbCr16`).
    case interleavedAYCbCr
    /// One plane with R, G, B, A per pixel in that order after the texture read (half float, float or
    /// 10-bit packed RGB with 2-bit alpha).
    case interleavedRGBA
    /// One plane of 4:2:2 Y′CbCr with four 16-bit words (Cb, Y′0, Cr, Y′1) per pair of pixels
    /// (CoreVideo `422YpCbCr16`, `v216`). The last word is unused at an odd frame width.
    case packedYCbCr422
}

/// The chroma resolution of a frame relative to its luma.
public enum VideoChromaSampling: Hashable, Sendable {
    case yuv444, yuv422, yuv420

    /// The subsampling `ChromaLocation.lumaOffset(for:)` takes, or nil for 4:4:4, which has no offset.
    public var subsampling: ChromaSubsampling? {
        switch self {
        case .yuv444: nil
        case .yuv422: .yuv422
        case .yuv420: .yuv420
        }
    }
}

/// One plane's size in texels and its component count.
public struct VideoPlaneDescriptor: Hashable, Sendable {
    public let width, height, components: Int

    public init(width: Int, height: Int, components: Int) {
        self.width = width
        self.height = height
        self.components = components
    }
}

/// Everything a source fetch needs to turn a frame's planes into full-resolution normalized samples:
/// layout, chroma resolution, how each stored component maps to a normalized read, and the signal's
/// CICP description (range, matrix and chroma siting). The fetch delivers range-coded Y′CbCr or R′G′B′
/// with alpha in the fourth lane; range decoding and the Y′CbCr matrix are plan stages (`signalStages`).
public struct VideoSourceDescriptor: Hashable, Sendable {
    /// Largest frame side accepted, in luma texels. Larger frames are rejected before any allocation.
    public static let maximumDimension = 16384

    /// The CoreVideo pixel format four-character code the frame came from. Metadata only.
    public let pixelFormat: UInt32
    public let width, height: Int
    public let layout: VideoPlaneLayout
    public let chroma: VideoChromaSampling
    /// How each stored color component maps to a normalized texture read. Alpha is always a normalized
    /// full-range read of its own storage.
    public let packing: SamplePacking
    public let signal: VideoSignalDescription
    public let hasAlpha: Bool

    public init(
        pixelFormat: UInt32, width: Int, height: Int, layout: VideoPlaneLayout, chroma: VideoChromaSampling,
        packing: SamplePacking, signal: VideoSignalDescription, hasAlpha: Bool
    ) throws {
        guard (1...Self.maximumDimension).contains(width), (1...Self.maximumDimension).contains(height) else {
            throw ColorError("Video frame dimensions must be between 1 and \(Self.maximumDimension).")
        }
        switch layout {
        case .biPlanarYCbCr:
            guard !hasAlpha else { throw ColorError("Bi-planar Y'CbCr frames carry no alpha.") }
        case .interleavedAYCbCr:
            guard chroma == .yuv444 else { throw ColorError("Interleaved Y'CbCr frames are 4:4:4.") }
        case .interleavedRGBA:
            guard chroma == .yuv444, signal.matrix == .identity else {
                throw ColorError("RGB frames are 4:4:4 with the identity matrix.")
            }
        case .packedYCbCr422:
            guard chroma == .yuv422, !hasAlpha, packing == .native(bits: 16) else {
                throw ColorError("Packed Y'CbCr frames require 4:2:2 sampling, native 16-bit words and no alpha.")
            }
            // Require a Y′CbCr matrix for which signalStages can decode the stored sample lanes.
            if signal.matrix != .bt2020Constant {
                _ = try YCbCr(matrix: signal.matrix)
            }
        }
        if layout != .interleavedRGBA, signal.matrix == .identity {
            throw ColorError("Y'CbCr frames need a Y'CbCr matrix, not identity.")
        }
        // Validate the packing and range pair once, so a descriptor always has a range decode.
        _ = try VideoRangeTransform(range: signal.range, packing: packing)
        self.pixelFormat = pixelFormat
        self.width = width
        self.height = height
        self.layout = layout
        self.chroma = chroma
        self.packing = packing
        self.signal = signal
        self.hasAlpha = hasAlpha
    }

    /// Plane sizes. Subsampled chroma planes round up, as CoreVideo sizes them for odd frame dimensions.
    public var planes: [VideoPlaneDescriptor] {
        switch layout {
        case .biPlanarYCbCr:
            let chromaWidth = chroma == .yuv444 ? width : (width + 1) / 2
            let chromaHeight = chroma == .yuv420 ? (height + 1) / 2 : height
            return [
                VideoPlaneDescriptor(width: width, height: height, components: 1),
                VideoPlaneDescriptor(width: chromaWidth, height: chromaHeight, components: 2),
            ]
        case .interleavedAYCbCr, .interleavedRGBA:
            return [VideoPlaneDescriptor(width: width, height: height, components: 4)]
        case .packedYCbCr422:
            return [VideoPlaneDescriptor(width: (width + 1) / 2, height: height, components: 4)]
        }
    }

    /// The chroma texel origin relative to the luma origin, in luma texels (zero for 4:4:4). An absent chroma
    /// location reads as `.left`, H.273's default for an unspecified location.
    public func chromaOffset(behavior: VideoBehaviorVersion = .v1) -> SIMD2<Double> {
        guard let subsampling = chroma.subsampling else { return .zero }
        return (signal.chromaLocation ?? .left).lumaOffset(for: subsampling, behavior: behavior)
    }

    /// Plan stages from the fetch's normalized reads to straight, encoded R′G′B′: storage packing, range and
    /// the Y′CbCr matrix. Non-constant luminance is one matrix stage; BT.2020 constant luminance is a range
    /// matrix followed by `.constantLuminance(inverse: true)`. Full-range native and float RGB need no stage.
    /// Use VideoMath.v2.signalStages(for:) to unpack MSB-packed RGB without a chroma offset.
    /// Narrow-range RGB and other matrices throw.
    public func signalStages(behavior: VideoBehaviorVersion = .v1) throws -> [TransformStage] {
        try signalStages(math: behavior.math)
    }

    func signalStages(math: VideoMath) throws -> [TransformStage] {
        let behavior = math.base
        let range = try VideoRangeTransform(range: signal.range, packing: packing, behavior: behavior)
        switch signal.matrix {
        case .identity:
            guard signal.range == .full else { throw ColorError("Narrow-range RGB frames are not supported.") }
            switch packing {
            case .normalizedFloat, .native: return []
            case .msbPacked:
                switch math.revision {
                case .v1: return [range.decodeStage()]
                case .v2: return [range.unpackRGBStage()]
                }
            }
        case .bt2020Constant:
            return [range.decodeStage(), .constantLuminance(inverse: true)]
        default:
            return [try YCbCr(matrix: signal.matrix, behavior: behavior).decodeStage(range: range)]
        }
    }
}

/// How alpha enters the video runtime. Color conversions take straight samples; associated (premultiplied)
/// samples enter only through one of the associated policies.
public enum AlphaPolicy: Hashable, Sendable {
    /// Color is straight; alpha passes beside it unchanged.
    case straight
    /// Color is associated and the plan has only linear stages (`.channels` and `.matrix` with a zero offset
    /// column), so it applies directly to associated RGB. Exact, and keeps emissive pixels (RGB > 0, A = 0).
    case associatedLinear
    /// Color is associated. Where alpha exceeds `threshold`, unassociate, run the plan and reassociate; at or
    /// below it, treat RGB as light with full coverage, run the plan and do not multiply by alpha.
    case associatedEmissive(threshold: Float = 0)

    /// Throws when the policy cannot run `plan`: `.associatedLinear` with a nonlinear stage, a threshold
    /// outside [0, 1), or a plan without three color channels.
    public func validate(_ plan: TransformPlan) throws {
        switch self {
        case .straight: return
        case .associatedLinear:
            for stage in plan.stages {
                switch stage {
                case .channels: continue
                case .matrix(let a, let b, let c) where a.w == 0 && b.w == 0 && c.w == 0: continue
                default:
                    throw ColorError(
                        "Associated-linear alpha requires a plan of channel stages and matrices without offsets.")
                }
            }
        case .associatedEmissive(let threshold):
            guard threshold.isFinite, threshold >= 0, threshold < 1 else {
                throw ColorError("The emissive alpha threshold must be in [0, 1).")
            }
        }
        guard plan.inputs >= 3, plan.outputs >= 3 else {
            throw ColorError("Associated alpha requires three color channels.")
        }
    }

    /// The CPU `Double` reference for one associated RGBA sample through `plan`. Alpha is returned unchanged.
    package func referenceEvaluate(_ plan: TransformPlan, _ rgba: SIMD4<Double>) throws -> SIMD4<Double> {
        try validate(plan)
        let color = SIMD4(rgba.x, rgba.y, rgba.z, 0)
        switch self {
        case .straight, .associatedLinear:
            let out = try plan.referenceEvaluate(color)
            return SIMD4(out.x, out.y, out.z, rgba.w)
        case .associatedEmissive(let threshold):
            let a = rgba.w
            // Compare in Float, as the GPU does, so CPU and Metal pick the same branch.
            if Float(a) > threshold {
                let out = try plan.referenceEvaluate(color / a) * a
                return SIMD4(out.x, out.y, out.z, a)
            }
            let out = try plan.referenceEvaluate(color)
            return SIMD4(out.x, out.y, out.z, a)
        }
    }
}
