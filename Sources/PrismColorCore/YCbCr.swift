import Foundation
import simd

/// How one component of a normalized sample is stored.
public enum SamplePacking: Hashable, Sendable {
    /// Code divided by 2^bits − 1. Use 8 for an r8Unorm read and 16 for a native r16Unorm read.
    case native(bits: Int)
    /// Code left-justified in a 16-bit UNORM word. Supported at 10 and 12 bits.
    case msbPacked(bits: Int)
    /// A float already in signal units, with zero denoting neutral chroma.
    case normalizedFloat
}

/// Maps stored Y'CbCr (or ICtCp) samples to signal units: nominal [0, 1] luma/intensity and
/// nominal [−0.5, 0.5] color differences centered at zero. Below-black and above-white survive.
public struct VideoRangeTransform: Sendable {
    private let pedestal, excursion: SIMD3<Double>
    private let codesPerReadUnit: Double
    private let maximumCode: Double?

    public init(
        range: VideoSignalRange, packing: SamplePacking, behavior: VideoBehaviorVersion = .v1
    ) throws {
        let bits: Int
        switch behavior {
        case .v1, .v2: break
        }
        switch packing {
        case .native(let depth) where [8, 10, 12, 16].contains(depth):
            bits = depth
            codesPerReadUnit = Double((1 << depth) - 1)
        case .msbPacked(let depth) where depth == 10 || depth == 12:
            // CoreVideo CVPixelBuffer.h: x420/x422/x444 and xf20/xf22/xf44.
            // Apple TN2162, v216 4:2:2 Compression Type: also documents 12-bit words.
            bits = depth
            codesPerReadUnit = Double(UInt16.max) / Double(1 << (UInt16.bitWidth - depth))
        case .normalizedFloat where range == .full:
            pedestal = .zero
            excursion = SIMD3(repeating: 1)
            codesPerReadUnit = 1
            maximumCode = nil
            return
        default:
            throw ColorError("Unsupported bit depth, sample packing or range.")
        }
        let maximum = Double((1 << bits) - 1)
        maximumCode = maximum
        switch range {
        case .narrow:
            // BT.601-7 §2.5.3, BT.709-6 items 3.4 and 4.6, BT.2020-2 Table 5,
            // BT.2100-3 Table 9 and H.273 v4 (07/2024) §8.3 equations 30–32.
            let factor = Double(1 << (bits - 8))
            pedestal = SIMD3(16, 128, 128) * factor
            excursion = SIMD3(219, 224, 224) * factor
        case .full:
            // BT.2100-3 Table 9 and H.273 v4 (07/2024) §8.3 equations 36–38.
            let neutral = Double(1 << (bits - 1))
            pedestal = SIMD3(0, neutral, neutral)
            excursion = SIMD3(repeating: maximum)
        }
    }

    /// Convert a normalized texture read to signal units without clipping.
    public func decode(_ read: SIMD3<Double>) -> SIMD3<Double> {
        (read * codesPerReadUnit - pedestal) / excursion
    }

    /// Return the normalized storage coordinate for a signal, before integer rounding.
    public func encode(_ signal: SIMD3<Double>) -> SIMD3<Double> {
        (signal * excursion + pedestal) / codesPerReadUnit
    }

    /// Round to unpacked integer codes. Limit finite results to the container's physical code range.
    public func quantize(_ signal: SIMD3<Double>) throws -> SIMD3<Int> {
        guard let maximumCode else { throw ColorError("Float samples have no integer code values.") }
        let codes = signal * excursion + pedestal
        guard codes.x.isFinite, codes.y.isFinite, codes.z.isFinite else {
            throw ColorError("Quantization requires finite code values.")
        }
        // BT.2100-3 Table 9 rounds ties away from zero. Use the container bounds so narrow-range
        // footroom and headroom survive even on interfaces that would reserve some of those codes.
        let rounded = codes.rounded(.toNearestOrAwayFromZero)
        return SIMD3<Int>(simd_clamp(rounded, .zero, SIMD3(repeating: maximumCode)))
    }

    fileprivate var decodeScale: SIMD3<Double> { SIMD3(repeating: codesPerReadUnit) / excursion }
    fileprivate var decodeOffset: SIMD3<Double> { -pedestal / excursion }

    /// Full-range RGB shares the luma scale across all lanes and has no chroma pedestal.
    func unpackRGBStage() -> TransformStage {
        videoMatrixStage(simd_double3x3(diagonal: SIMD3(repeating: decodeScale.x)))
    }

    /// Decode range and packing with one affine stage.
    public func decodeStage() -> TransformStage {
        videoMatrixStage(simd_double3x3(diagonal: decodeScale), offset: decodeOffset)
    }
}

private func videoMatrixStage(_ matrix: simd_double3x3, offset: SIMD3<Double> = .zero) -> TransformStage {
    // MetalProgram dots each row with (x, y, z, 1). The fourth element is the additive offset.
    let rows = matrix.transpose
    return .matrix(
        SIMD4(SIMD3<Float>(rows[0]), Float(offset.x)),
        SIMD4(SIMD3<Float>(rows[1]), Float(offset.y)),
        SIMD4(SIMD3<Float>(rows[2]), Float(offset.z)))
}

// ITU-R BT.2020-2 Table 4 (also BT.2100-3 Tables 5–6).
private let bt2020Luma = SIMD3<Double>(0.2627, 0.6780, 0.0593)

/// Non-constant-luminance conversion between straight R'G'B' and range-decoded Y'CbCr.
public struct YCbCr: Sendable {
    /// R', G', B' weights for Y'.
    public let lumaCoefficients: SIMD3<Double>
    private let rgbToSignal, signalToRGB: simd_double3x3

    public init(matrix: CICPMatrixCoefficients, behavior: VideoBehaviorVersion = .v1) throws {
        switch (behavior, matrix) {
        case (.v1, .bt601_525), (.v1, .bt601_625), (.v2, .bt601_525), (.v2, .bt601_625):
            // ITU-R BT.601-7 §2.5.1 and Table 1. The 525- and 625-line systems share these weights.
            lumaCoefficients = SIMD3(0.299, 0.587, 0.114)
        case (.v1, .bt709), (.v2, .bt709):
            // ITU-R BT.709-6 item 3.2.
            lumaCoefficients = SIMD3(0.2126, 0.7152, 0.0722)
        case (.v1, .bt2020NonConstant), (.v2, .bt2020NonConstant):
            lumaCoefficients = bt2020Luma
        case (.v1, _), (.v2, _):
            throw ColorError("Unsupported non-constant-luminance matrix code \(matrix.rawValue).")
        }

        // Derive Cb and Cr from (B' − Y') / (2(1 − Kb)) and (R' − Y') / (2(1 − Kr)).
        // H.273 v4 (07/2024) §8.3 Table 4 and equations 45–47, BT.601-7 §2.5.2,
        // BT.709-6 item 3.3 and BT.2020-2 Table 4.
        let k = lumaCoefficients
        let cb = (SIMD3(0, 0, 1) - k) / (2 * (1 - k.z))
        let cr = (SIMD3(1, 0, 0) - k) / (2 * (1 - k.x))
        rgbToSignal = simd_double3x3(rows: [k, cb, cr])
        signalToRGB = rgbToSignal.inverse
    }

    public func encode(_ rgb: SIMD3<Double>) -> SIMD3<Double> { rgbToSignal * rgb }
    public func decode(_ signal: SIMD3<Double>) -> SIMD3<Double> { signalToRGB * signal }
    public func encodeStage() -> TransformStage { videoMatrixStage(rgbToSignal) }
    public func decodeStage() -> TransformStage { videoMatrixStage(signalToRGB) }

    /// Decode a normalized texture read directly to straight, encoded R'G'B'.
    public func decodeStage(range: VideoRangeTransform) -> TransformStage {
        let matrix = signalToRGB * simd_double3x3(diagonal: range.decodeScale)
        return videoMatrixStage(matrix, offset: signalToRGB * range.decodeOffset)
    }
}

/// BT.2020 constant-luminance conversion between straight R'G'B' and range-decoded Y'cCbcCrc.
public struct BT2020ConstantLuminance: Sendable {
    private let alpha, beta: Double
    private let blueNegative, bluePositive, redNegative, redPositive: Double

    public init(behavior: VideoBehaviorVersion = .v1) {
        switch behavior {
        case .v1, .v2:
            // ITU-R BT.2020-2 Table 4: smooth solution to its two OETF equations.
            alpha = 1.09929682680944
            beta = 0.018053968510807
        }
        // BT.2020-2 Table 4 and H.273 v4 (07/2024) §8.3 equations 66–75.
        // Derive the negative and positive color-difference excursions from the luma weights and OETF.
        blueNegative = 2 * Self.oetf(1 - bt2020Luma.z, alpha: alpha, beta: beta)
        bluePositive = 2 * (1 - Self.oetf(bt2020Luma.z, alpha: alpha, beta: beta))
        redNegative = 2 * Self.oetf(1 - bt2020Luma.x, alpha: alpha, beta: beta)
        redPositive = 2 * (1 - Self.oetf(bt2020Luma.x, alpha: alpha, beta: beta))
    }

    public func encode(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
        let linear = SIMD3(inverseOETF(rgb.x), inverseOETF(rgb.y), inverseOETF(rgb.z))
        let y = Self.oetf(simd_dot(bt2020Luma, linear), alpha: alpha, beta: beta)
        let blue = rgb.z - y
        let red = rgb.x - y
        return SIMD3(y, blue / (blue <= 0 ? blueNegative : bluePositive),
                     red / (red <= 0 ? redNegative : redPositive))
    }

    public func decode(_ signal: SIMD3<Double>) -> SIMD3<Double> {
        let red = signal.x + signal.z * (signal.z <= 0 ? redNegative : redPositive)
        let blue = signal.x + signal.y * (signal.y <= 0 ? blueNegative : bluePositive)
        let green = (inverseOETF(signal.x) - bt2020Luma.x * inverseOETF(red)
                     - bt2020Luma.z * inverseOETF(blue)) / bt2020Luma.y
        return SIMD3(red, Self.oetf(green, alpha: alpha, beta: beta), blue)
    }

    // Continue the BT.2020-2 Table 4 linear segment for negative samples.
    private static func oetf(_ linear: Double, alpha: Double, beta: Double) -> Double {
        linear < beta ? 4.5 * linear : alpha * pow(linear, 0.45) - (alpha - 1)
    }

    private func inverseOETF(_ encoded: Double) -> Double {
        encoded < 4.5 * beta ? encoded / 4.5 : pow((encoded + (alpha - 1)) / alpha, 1 / 0.45)
    }

    /// The same equations as `encode` and `decode` for CPU `Float` and Metal. In `Double` they agree with
    /// `encode` and `decode` bit for bit (`VideoSourceTests`).
    func evaluate<S: CurveScalar>(_ value: (S, S, S), inverse: Bool) -> (S, S, S) {
        let a = S(alpha), b = S(beta), four = S(4.5), one = S(1)
        func oetf(_ x: S) -> S { S.below(x, b, { four * x }, { a * S.power(x, S(0.45)) - (a - one) }) }
        func linear(_ x: S) -> S {
            S.below(x, S(4.5 * beta), { x / four }, { S.power((x + (a - one)) / a, S(1 / 0.45)) })
        }
        // Scale a color difference by its negative excursion at and below zero and its positive one above.
        func scale(_ x: S, _ negative: Double, _ positive: Double, divide: Bool) -> S {
            S.below(S(0), x, { divide ? x / S(positive) : x * S(positive) },
                    { divide ? x / S(negative) : x * S(negative) })
        }
        let k = bt2020Luma
        if inverse {
            let red = value.0 + scale(value.2, redNegative, redPositive, divide: false)
            let blue = value.0 + scale(value.1, blueNegative, bluePositive, divide: false)
            let green = (linear(value.0) - S(k.x) * linear(red) - S(k.z) * linear(blue)) / S(k.y)
            return (red, oetf(green), blue)
        }
        let y = oetf(S(k.x) * linear(value.0) + S(k.y) * linear(value.1) + S(k.z) * linear(value.2))
        return (y, scale(value.2 - y, blueNegative, bluePositive, divide: true),
                scale(value.0 - y, redNegative, redPositive, divide: true))
    }

    /// `evaluate` in `Double` and `Float`, for tests that hold the shared equations to `encode` and `decode`.
    package func sharedEquations(_ value: SIMD3<Double>, inverse: Bool) -> SIMD3<Double> {
        let (x, y, z) = evaluate((value.x, value.y, value.z), inverse: inverse)
        return SIMD3(x, y, z)
    }
    package func sharedEquations(_ value: SIMD3<Float>, inverse: Bool) -> SIMD3<Float> {
        let (x, y, z) = evaluate((value.x, value.y, value.z), inverse: inverse)
        return SIMD3(x, y, z)
    }

    /// MSL statements that replace `rgb` (an lvalue `float3` expression) by its forward or inverse conversion.
    public func metalStatements(_ rgb: String, inverse: Bool) -> String {
        let (x, y, z) = evaluate(
            (ShaderScalar("c.x"), ShaderScalar("c.y"), ShaderScalar("c.z")), inverse: inverse)
        return "{ float3 c = \(rgb); \(rgb) = float3(\(x.source), \(y.source), \(z.source)); }\n"
    }
}

/// BT.2100 ICtCp in signal units. PQ uses BT.2020 display-linear RGB in cd/m² (0…10,000).
/// HLG uses BT.2020 relative scene-linear RGB (0…1).
public struct ICtCp: Sendable {
    private let function: TransferFunction
    private let encodedLMSToSignal, signalToEncodedLMS: simd_double3x3

    // ITU-R BT.2100-3 Table 7, common LMS matrix for PQ and HLG.
    private static let rgbToLMS = simd_double3x3(rows: [
        SIMD3(1688, 2146, 262) / 4096,
        SIMD3(683, 2951, 462) / 4096,
        SIMD3(99, 309, 3688) / 4096,
    ])
    private static let lmsToRGB = rgbToLMS.inverse

    public init(transfer: CICPTransferCharacteristics, behavior: VideoBehaviorVersion = .v1) throws {
        let chromaT, chromaP: SIMD3<Double>
        switch (behavior, transfer) {
        case (.v1, .pq), (.v2, .pq):
            // ITU-R BT.2100-3 Tables 4 and 7, PQ inverse EOTF and color differences.
            function = .pq
            chromaT = SIMD3(6610, -13613, 7003) / 4096
            chromaP = SIMD3(17933, -17390, -543) / 4096
        case (.v1, .hlg), (.v2, .hlg):
            // ITU-R BT.2100-3 Tables 5 and 7, HLG OETF and color differences.
            function = .hlg
            chromaT = SIMD3(3625, -7465, 3840) / 4096
            chromaP = SIMD3(9500, -9212, -288) / 4096
        case (.v1, _), (.v2, _):
            throw ColorError("ICtCp requires a PQ or HLG transfer characteristic.")
        }
        // ITU-R BT.2100-3 Table 7, intensity.
        encodedLMSToSignal = simd_double3x3(rows: [SIMD3(0.5, 0.5, 0), chromaT, chromaP])
        signalToEncodedLMS = encodedLMSToSignal.inverse
    }

    public func encode(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
        let lms = Self.rgbToLMS * rgb
        return encodedLMSToSignal * SIMD3(function.encode(lms.x), function.encode(lms.y), function.encode(lms.z))
    }

    public func decode(_ signal: SIMD3<Double>) -> SIMD3<Double> {
        let lms = signalToEncodedLMS * signal
        return Self.lmsToRGB * SIMD3(function.decode(lms.x), function.decode(lms.y), function.decode(lms.z))
    }

    public func encodeStages() -> [TransformStage] {
        [videoMatrixStage(Self.rgbToLMS)] + transferStages(encoding: true) + [videoMatrixStage(encodedLMSToSignal)]
    }

    public func decodeStages() -> [TransformStage] {
        [videoMatrixStage(signalToEncodedLMS)] + transferStages(encoding: false) + [videoMatrixStage(Self.lmsToRGB)]
    }

    private func transferStages(encoding: Bool) -> [TransformStage] {
        (0..<3).map { .transfer(channel: $0, function: function, encoding: encoding) }
    }
}

/// Chroma subsampling of a frame. Use one chroma offset for both Cb and Cr.
public enum ChromaSubsampling: Hashable, Sendable {
    case yuv420, yuv422
}

extension ChromaLocation {
    /// Position of the top-left chroma texel center measured from the top-left luma texel center,
    /// in luma texels, with x increasing to the right and y increasing down.
    public func lumaOffset(for subsampling: ChromaSubsampling, behavior: VideoBehaviorVersion = .v1) -> SIMD2<Double> {
        // H.273 v4 (07/2024) §8.7 Table 8 and Figures 10–11 define the frame offsets for 4:2:0.
        let offset: SIMD2<Double>
        switch (behavior, self) {
        case (.v1, .left), (.v2, .left): offset = SIMD2(0, 0.5)
        case (.v1, .center), (.v2, .center): offset = SIMD2(0.5, 0.5)
        case (.v1, .topLeft), (.v2, .topLeft): offset = .zero
        case (.v1, .top), (.v2, .top): offset = SIMD2(0.5, 0)
        case (.v1, .bottomLeft), (.v2, .bottomLeft): offset = SIMD2(0, 1)
        case (.v1, .bottom), (.v2, .bottom): offset = SIMD2(0.5, 1)
        }
        // H.266 v3 (09/2023) §6.2 Figure 2 places 4:2:2 chroma on each luma row.
        // Project an explicit location tag horizontally. For nominal co-sited 4:2:2 use .left.
        return subsampling == .yuv420 ? offset : SIMD2(offset.x, 0)
    }
}
