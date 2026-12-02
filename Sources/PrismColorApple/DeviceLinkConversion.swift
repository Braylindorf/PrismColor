@preconcurrency import ColorSync
import Foundation
import PrismColorCore

/// A device link contains the complete transform and both device channel layouts.
public final class DeviceLinkConversion {
    static let reason = "Apply the device link as a single ColorSync device-to-device transform."
    public let route = ConversionRoute.colorSyncFallback(reason: DeviceLinkConversion.reason)
    public let inputChannels, outputChannels: Int
    private let transform: ColorSyncTransform

    /// Uses the profile's embedded intent and separation, including any baked-in black point mapping.
    public init(_ profile: ICCProfile) throws {
        guard profile.deviceClass == .deviceLink, let inputs = profile.colorModel.channelCount,
            let outputs = ProfileColorModel(iccSignature: profile.pcs).channelCount,
            let sync = ColorSyncProfileCreate(profile.bytes as CFData, nil)?.takeRetainedValue()
        else { throw ColorError("Expected a device link with supported channel layouts.", reason: .unsupportedConversion) }
        let entry: [String: Any] = [
            kColorSyncProfile.takeUnretainedValue() as String: sync,
            kColorSyncTransformTag.takeUnretainedValue() as String:
                kColorSyncTransformDeviceToDevice.takeUnretainedValue(),
            kColorSyncRenderingIntent.takeUnretainedValue() as String:
                kColorSyncRenderingIntentUseProfileHeader.takeUnretainedValue(),
        ]
        guard let made = ColorSyncTransformCreate([entry] as CFArray, nil)?.takeRetainedValue() else {
            throw ColorError("ColorSync rejected the device link.", reason: .transformCreationFailed)
        }
        inputChannels = inputs
        outputChannels = outputs
        transform = made
    }

    /// Applies the link to packed straight samples in the native ColorSync encoding.
    public func convert(_ input: [Float]) throws -> [Float] {
        try convert(input, depth: kColorSync32BitFloat)
    }

    /// Rounds the resulting device channels to nearest at the input precision.
    public func convert8(_ input: [UInt8]) throws -> [UInt8] {
        try convert(input, depth: kColorSync8BitInteger).map { ColorConversion.code(Double($0)) }
    }

    /// Rounds the resulting device channels to nearest at the input precision.
    public func convert16(_ input: [UInt16]) throws -> [UInt16] {
        try convert(input, depth: kColorSync16BitInteger).map { ColorConversion.code(Double($0)) }
    }

    private func convert<T>(_ input: [T], depth: ColorSyncDataDepth) throws -> [Float] {
        guard input.count.isMultiple(of: inputChannels) else {
            throw ColorError("Incomplete device-link input.", reason: .invalidSamples)
        }
        let count = input.count / inputChannels
        guard count <= Int.max / MemoryLayout<Float>.stride / outputChannels else {
            throw ColorError("Converted buffer too large.", reason: .insufficientOutputCapacity)
        }
        var result = [Float](repeating: 0, count: count * outputChannels)
        try input.withUnsafeBufferPointer { src in
            try result.withUnsafeMutableBufferPointer { dst in
                guard count > 0, let s = src.baseAddress, let d = dst.baseAddress else { return }
                try ColorConversion.run(transform, count, s, inputChannels, d, outputChannels, depth)
            }
        }
        return result
    }
}
