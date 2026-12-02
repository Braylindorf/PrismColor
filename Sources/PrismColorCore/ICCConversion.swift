import Foundation
import simd

/// A pair of ICC tag transforms connected in D50 XYZ. Unsupported stages throw UnsupportedICCTransform.
public struct ICCConversion: Sendable {
    let input, output: ICCProfileLeg
    let paperWhite: SIMD4<Double>?
    let zeroInkChannels: Int
    let boundXYZ: Bool
    let connectsLab: Bool
    let scale, offset: XYZ
    /// Estimated neutral luminances in relative PCSXYZ. Both are zero with compensation disabled.
    public let sourceBlack, destinationBlack: Double

    public init(
        from source: ICCProfile, to destination: ICCProfile, intent: RenderingIntent,
        policy: ICCPolicy = .specification, compensateBlack: Bool = false, paperWhite mode: PaperWhiteMode = .profile
    ) throws {
        try self.init(from: source, to: destination, intent: intent, policy: policy,
                      compensateBlack: compensateBlack, paperWhite: mode, connectsLab: false)
    }

    // The explicit PCS endpoint is only used by LabConversion. Keep released device routes unchanged.
    package init(
        from source: ICCProfile, to destination: ICCProfile, intent: RenderingIntent,
        policy: ICCPolicy, compensateBlack: Bool, paperWhite mode: PaperWhiteMode, connectsLab: Bool
    ) throws {
        self.connectsLab = connectsLab
        let sourceIsLab = connectsLab && source.colorModel == .lab
        let destinationIsLab = connectsLab && destination.colorModel == .lab
        input = sourceIsLab ? .labPCS : try ICCProfileLeg(source, forward: true, intent: intent, policy: policy)
        output = destinationIsLab ? .labPCS : try ICCProfileLeg(destination, forward: false, intent: intent, policy: policy)
        zeroInkChannels = mode == .zeroInk && destination.colorModel == .cmyk &&
            [.rgb, .gray].contains(source.colorModel) ? source.colorModel.channelCount ?? 0 : 0
        // Under media-relative intent unprinted stock represents the additive device white.
        if policy == .prismV1, intent == .relativeColorimetric, source.colorModel == .cmyk {
            switch destination.colorModel {
            case .rgb: paperWhite = [1, 1, 1, 0]
            case .gray: paperWhite = [1, 0, 0, 0]
            default: paperWhite = nil
            }
        } else {
            paperWhite = nil
        }
        // The uncompensated Lab → XYZ bridge has a zero floor. The ISO map takes signed tristimulus values.
        boundXYZ =
            !connectsLab && policy == .prismV1 && source.pcs == "Lab " && destination.pcs == "XYZ "
            && (!compensateBlack || intent == .absoluteColorimetric)
        if compensateBlack && intent != .absoluteColorimetric {
            sourceBlack = sourceIsLab ? 0 : try ICCBlackPoint(source, policy: policy).source(intent: intent)
            destinationBlack = destinationIsLab ? 0 : try ICCBlackPoint(destination, policy: policy).destination(
                intent: intent, usesLookup: output.usesLookup)
        } else {
            sourceBlack = 0
            destinationBlack = 0
        }
        if intent == .absoluteColorimetric {
            func white(_ p: ICCProfile) throws -> XYZ {
                if policy == .prismV1 && p.deviceClass == .display { return Colorimetry.d50 }
                guard let w = p.whitePoint, w.min() > 0 else {
                    throw ColorError("Missing or invalid ICC media white.", reason: .invalidICC)
                }
                return w
            }
            scale = try (sourceIsLab ? Colorimetry.d50 : white(source)) / (destinationIsLab ? Colorimetry.d50 : white(destination))
            offset = .zero
        } else {
            let slope = (1 - destinationBlack) / (1 - sourceBlack)
            scale = XYZ(repeating: slope)
            offset = Colorimetry.d50 * (1 - slope)
        }
    }

    /// Device channels occupy the leading lanes, normalized to 0…1. The PCS is D50 XYZ.
    public func convert(_ sample: SIMD4<Double>) -> SIMD4<Double> {
        if zeroInkChannels > 0 && (0..<zeroInkChannels).allSatisfy({ sample[$0] == 1 }) { return .zero }
        if let paperWhite, sample == .zero { return paperWhite }
        let xyz = input.toXYZ(sample, extendedLinear: connectsLab) * scale + offset
        return output.fromXYZ(boundXYZ ? simd_max(.zero, xyz) : xyz, extendedLinear: connectsLab)
    }
}
