import Foundation

/// Interleaved native-endian UInt16 normalized output tuples. Last input dimension varies fastest.
public struct LookupTable: Sendable {
    public let grid: [Int]
    public let outputs: Int
    public let data: Data

    public init(grid: [Int], outputs: Int, data: Data) throws {
        guard (1...15).contains(grid.count), (1...15).contains(outputs) else {
            throw ColorError("Invalid LUT channel count.")
        }
        var size = 2 * outputs
        for n in grid {
            guard n >= 2, n <= 65536, size <= data.count / n else {
                throw ColorError("Invalid LUT grid or truncated LUT.")
            }
            size *= n
        }
        guard size == data.count else { throw ColorError("LUT byte length disagrees with its grid.") }
        self.grid = grid
        self.outputs = outputs
        self.data = data
    }
}

public enum TransformStage: Sendable {
    case channels([Int])
    case sampled(channel: Int, samples: [Float])
    case parametric(channel: Int, curve: ParametricCurve, signedReflection: Bool)
    case transfer(channel: Int, function: TransferFunction, encoding: Bool)
    case matrix(SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
    case lookup(LookupTable)
    case hlgDisplay(peak: Double, gamma: Double, inverse: Bool)
    /// Full Float interpolation of an ICC CLUT, including the fourth axis.
    case preciseLookup(LookupTable)
    case inverseCurve(channel: Int, curve: ToneCurve)
    case xyzToLab
    case labToXYZ
    case clampUnit(channel: Int)
    /// Return exact linear white for the original four-channel zero-ink sample.
    case paperWhite
    /// Set all four inks to zero for exact white in the original additive channels.
    case zeroInk(channels: Int)
    case clampNegative
    /// BT.2020 constant luminance on three channels, evaluated with `VideoBehaviorVersion.v1`. Forward maps
    /// straight R'G'B' to range-decoded Y'cCbcCrc; `inverse` maps Y'cCbcCrc back to R'G'B'.
    case constantLuminance(inverse: Bool)
    /// ACES Reference Gamut Compression on ACEScg.
    case gamutCompress(GamutCompression)
    /// The ACES 2.0 Output Transform for one display preset, forward or inverse.
    case aces2Output(ACESOutputTransform)
    /// The BT.2390 EETF (Report ITU-R BT.2408-9 Annex 5) on display-linear BT.2020 cd/m².
    case bt2390ToneMap(BT2390ToneMap)
    /// Prism Filmic: scene-linear BT.2020 in, display-linear BT.2020 cd/m² out.
    case filmicView(PrismFilmic)
    /// A Float32 shaper and 3D lookup table.
    case floatLookup(FloatLookupTable)
    /// ASC CDL.
    case cdl(CDLParameters)
    /// A CLF `Log` node.
    case clfLog(CLFLogCurve)
    /// A CLF `Exponent` node.
    case clfExponent(CLFExponentCurve)
    /// Exposure, contrast, saturation, white balance and offset.
    case primaryGrade(PrimaryGrade)
    /// Lift, gamma, gain and offset per channel and master, or luminance-preserving color wheels.
    case liftGammaGain(LiftGammaGain)
    /// Master, per-channel and luma tone curves.
    case toneCurves(ToneCurves)
    /// Hue and saturation curves in OKLCh.
    case hueCurves(HueCurves)
    /// Grade stages limited to a qualifier's matte.
    case qualifiedGrade(QualifiedGrade)
    /// A chroma keyer: RGB passes through and lane 3 becomes the key's matte.
    case chromaKey(ChromaKey)
    /// Spill suppression for a key color.
    case spillSuppress(SpillSuppression)
    /// EBU R 103 soft legalizer on range-decoded R′G′B′.
    case broadcastLegalize(BroadcastLegalizer)

    /// The analytic stage a case carries, or nil for the original stage forms.
    package var analytic: (any AnalyticStage)? {
        switch self {
        case .gamutCompress(let s): s
        case .aces2Output(let s): s
        case .bt2390ToneMap(let s): s
        case .filmicView(let s): s
        case .floatLookup(let s): s
        case .cdl(let s): s
        case .clfLog(let s): s
        case .clfExponent(let s): s
        case .primaryGrade(let s): s
        case .liftGammaGain(let s): s
        case .toneCurves(let s): s
        case .hueCurves(let s): s
        case .qualifiedGrade(let s): s
        case .chromaKey(let s): s
        case .spillSuppress(let s): s
        case .broadcastLegalize(let s): s
        default: nil
        }
    }
}

public struct TransformPlan: Sendable {
    package static let sampledCurveLengths = 2...65_536

    public let inputs, outputs: Int
    public let stages: [TransformStage]
    public init(inputs: Int, stages: [TransformStage]) throws {
        guard (1...15).contains(inputs), stages.count <= 1024 else { throw ColorError("Invalid plan width or length.") }
        var width = inputs
        for stage in stages {
            switch stage {
            case .channels(let indices):
                guard (1...15).contains(indices.count), indices.allSatisfy({ (0..<width).contains($0) }) else {
                    throw ColorError("Invalid channel map.")
                }
                width = indices.count
            case .sampled(let c, let samples):
                guard (0..<width).contains(c), Self.sampledCurveLengths.contains(samples.count), samples.allSatisfy(\.isFinite)
                else {
                    throw ColorError("Invalid sampled curve.")
                }
            case .parametric(let c, _, _), .transfer(let c, _, _):
                guard (0..<width).contains(c) else { throw ColorError("Curve channel outside current stage width.") }
            case .matrix(let a, let b, let c):
                guard width == 3, [a, b, c].allSatisfy({ row in (0..<4).allSatisfy { row[$0].isFinite } }) else {
                    throw ColorError("Expected a finite matrix on three input channels.")
                }
            case .lookup(let table), .preciseLookup(let table):
                guard table.grid.count == width else { throw ColorError("LUT input width mismatch.") }
                width = table.outputs
            case .hlgDisplay(let peak, let gamma, _):
                guard width == 3, peak > 0, gamma > 0, peak.isFinite, gamma.isFinite else {
                    throw ColorError("Invalid HLG display parameters.")
                }
            case .inverseCurve(let c, let curve):
                guard (0..<width).contains(c) else { throw ColorError("Invalid inverse curve channel.") }
                if case .sampled(let t) = curve, !Self.sampledCurveLengths.contains(t.count) {
                    throw ColorError("Invalid inverse curve length.")
                }
            case .labToXYZ, .xyzToLab:
                guard width == 3 else { throw ColorError("Lab requires three channels.") }
            case .constantLuminance:
                guard width == 3 else { throw ColorError("Constant luminance requires three channels.") }
            case .gamutCompress, .aces2Output, .bt2390ToneMap, .filmicView, .floatLookup, .cdl, .clfLog, .clfExponent,
             .primaryGrade, .liftGammaGain, .toneCurves, .hueCurves, .qualifiedGrade,
             .chromaKey, .spillSuppress, .broadcastLegalize:
                guard width == 3 else { throw ColorError("Video rendering and look stages require three channels.") }
                try stage.analytic?.validate()
            case .zeroInk(let channels):
                guard channels == inputs, [1,3].contains(inputs), width == 4 else { throw ColorError("Expected RGB or gray to CMYK.") }
            case .paperWhite:
                guard inputs == 4, width == 3 || width == 1 else { throw ColorError("Expected CMYK to RGB.") }
            case .clampUnit(let c):
                guard (0..<width).contains(c) else { throw ColorError("Clamp channel outside stage width.") }
            case .clampNegative: break
            }
        }
        self.inputs = inputs
        self.outputs = width
        self.stages = stages
    }
}
