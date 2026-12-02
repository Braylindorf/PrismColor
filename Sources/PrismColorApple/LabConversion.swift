@preconcurrency import ColorSync
import PrismColorCore

/// One prepared conversion between D50 CIELAB and the device channels of an RGB, Gray or CMYK profile.
/// Device integers span their full unsigned range. Device floats use nominal 0…1. Lab floats carry
/// literal L*, a*, b*. Samples are straight and tightly packed, with alpha in a separate plane.
public struct LabConversion: Sendable {
    /// Which side carries literal D50 Lab.
    public enum Direction: Sendable {
        case deviceToLab
        case labToDevice
    }

    private let conversion: ColorConversion
    /// Transform implementation selected by the profile pair evaluator.
    public var route: ConversionRoute { conversion.route }
    /// Options used to select and connect the profile legs.
    public var options: ConversionOptions { conversion.options }
    /// Number of scalar channels per input sample.
    public var inputChannels: Int { conversion.inputChannels }
    /// Number of scalar channels per output sample.
    public var outputChannels: Int { conversion.outputChannels }

    private static let systemLab = Result {
        try AppleProfile.colorSyncNamed(kColorSyncGenericLabProfile.takeUnretainedValue())
    }

    /// Prepares the requested leg using the same intent, policy and compensation rules as ColorConversion.
    public init(
        profile: AppleProfile, direction: Direction, options: ConversionOptions = .init()
    ) throws {
        guard [.rgb, .gray, .cmyk].contains(profile.colorModel) else {
            throw ColorError("Expected an RGB, gray or CMYK device profile.", reason: .unsupportedConversion)
        }
        let lab = try Self.systemLab.get()
        let (source, destination) = direction == .deviceToLab ? (profile, lab) : (lab, profile)
        conversion = try ColorConversion.make(from: source, to: destination, options: options, connectsLab: true)
    }

    /// Converts one finite sample, with channels in leading lanes and unused lanes zero.
    /// Owned routes evaluate in Double and preserve signed and super-white unit-curve values.
    /// Platform routes evaluate at the CMM's Float32 precision.
    public func convert(_ sample: SIMD4<Double>) throws -> SIMD4<Double> {
        guard (0..<inputChannels).allSatisfy({ sample[$0].isFinite }) else {
            throw ColorError("Expected finite color samples.", reason: .invalidSamples)
        }
        if let owned = conversion.ownedBatch?.reference { return owned.convert(sample) }
        let output = try convert((0..<inputChannels).map { Float(sample[$0]) })
        var result = SIMD4<Double>.zero
        for c in 0..<outputChannels { result[c] = Double(output[c]) }
        return result
    }

    /// Converts straight packed Float32 channels. The Lab side carries literal L*, a*, b*.
    public func convert(_ input: [Float]) throws -> [Float] {
        try packed(input, precision: .float32, encoding: nil)
    }

    /// Converts straight packed UInt8 channels, using `encoding` on the Lab side.
    public func convert8(_ input: [UInt8], encoding: LabEncoding) throws -> [UInt8] {
        try packed(input, precision: .uInt8, encoding: encoding)
    }

    /// Converts straight packed host-endian UInt16 channels, using `encoding` on the Lab side.
    public func convert16(_ input: [UInt16], encoding: LabEncoding) throws -> [UInt16] {
        try packed(input, precision: .uInt16, encoding: encoding)
    }

    /// Describes the owned Metal stages for straight Float channels, including literal Lab coordinates.
    /// ColorSync-managed routes return their unsupported reason.
    public func inspectPlan() -> PlanInspection {
        guard conversion.ownedBatch != nil else {
            return .unsupported("The platform Lab endpoint does not expose literal Lab stages.")
        }
        return conversion.inspectPlan()
    }

    private func packed<T: SIMDScalar & AdditiveArithmetic>(
        _ input: [T], precision: SampleLayout.Precision, encoding: LabEncoding?
    ) throws -> [T] {
        guard input.count.isMultiple(of: inputChannels) else {
            throw ColorError("Incomplete packed color sample.", reason: .invalidSamples)
        }
        let count = input.count / inputChannels
        guard count <= Int.max / MemoryLayout<T>.stride / outputChannels else {
            throw ColorError("Converted buffer too large.", reason: .insufficientOutputCapacity)
        }
        let codec = encoding?.codec(wide: precision == .uInt16)
        var output = [T](repeating: .zero, count: count * outputChannels)
        try input.withUnsafeBytes { src in
            try output.withUnsafeMutableBytes { dst in
                try conversion.convertPacked(src, layout: conversion.inputLayout(precision: precision),
                    into: dst, precision: precision, inputLab: conversion.readsLabPCS ? codec : nil,
                    outputLab: conversion.writesLabPCS ? codec : nil)
            }
        }
        return output
    }
}

extension ColorConversion {
    // ColorSync uses L/100 and (chroma + 128)/256; file codecs belong outside the CMM.
    func runPlatformLab(
        _ count: Int, _ src: UnsafeRawPointer, _ sourcePrecision: SampleLayout.Precision,
        _ dst: UnsafeMutableRawPointer, _ destinationPrecision: SampleLayout.Precision,
        inputLab: LabIntegerCodec?, outputLab: LabIntegerCodec?
    ) throws {
        func run(_ output: UnsafeMutablePointer<Float>) throws {
            if readsLabPCS {
                let read = Self.labCodeReader(src, precision: sourcePrecision)
                try withUnsafeTemporaryAllocation(of: Float.self, capacity: count * 3) { temp in
                    guard let p = temp.baseAddress else { return }
                    for i in stride(from: 0, to: temp.count, by: 3) {
                        let value = read(i)
                        let lab = inputLab?.decode(value) ?? value
                        p[i] = Float(lab.x / 100)
                        p[i + 1] = Float(lab.y / 256 + 0.5)
                        p[i + 2] = Float(lab.z / 256 + 0.5)
                    }
                    try convertChunk(0, p, output, count, kColorSync32BitFloat)
                }
            } else {
                switch sourcePrecision {
                case .uInt8: try convertChunk(0, src.assumingMemoryBound(to: UInt8.self), output, count, kColorSync8BitInteger)
                case .uInt16: try convertChunk(0, src.assumingMemoryBound(to: UInt16.self), output, count, kColorSync16BitInteger)
                case .float32: try convertChunk(0, src.assumingMemoryBound(to: Float.self), output, count, kColorSync32BitFloat)
                }
            }
        }
        if !writesLabPCS && destinationPrecision == .float32 {
            try run(dst.assumingMemoryBound(to: Float.self))
            return
        }
        try withUnsafeTemporaryAllocation(of: Float.self, capacity: count * outputChannels) { temp in
            guard let p = temp.baseAddress else { return }
            try run(p)
            if writesLabPCS {
                let write = Self.labCodeWriter(dst, precision: destinationPrecision)
                for i in stride(from: 0, to: temp.count, by: 3) {
                    let lab = Lab(Double(p[i]) * 100, (Double(p[i + 1]) - 0.5) * 256, (Double(p[i + 2]) - 0.5) * 256)
                    write(i, outputLab?.encode(lab) ?? lab)
                }
            } else if destinationPrecision == .uInt8 {
                let output = dst.assumingMemoryBound(to: UInt8.self)
                for i in temp.indices { output[i] = Self.code(Double(p[i])) }
            } else {
                let output = dst.assumingMemoryBound(to: UInt16.self)
                for i in temp.indices { output[i] = Self.code(Double(p[i])) }
            }
        }
    }

    static func labCodeReader(_ base: UnsafeRawPointer, precision: SampleLayout.Precision) -> (Int) -> Lab {
        func read<T: BinaryInteger>(_ p: UnsafePointer<T>, _ i: Int) -> Lab {
            [Double(p[i]), Double(p[i + 1]), Double(p[i + 2])]
        }
        switch precision {
        case .uInt8:
            let p = base.assumingMemoryBound(to: UInt8.self)
            return { read(p, $0) }
        case .uInt16:
            let p = base.assumingMemoryBound(to: UInt16.self)
            return { read(p, $0) }
        case .float32:
            let p = base.assumingMemoryBound(to: Float.self)
            return { i in [Double(p[i]), Double(p[i + 1]), Double(p[i + 2])] }
        }
    }

    static func labCodeWriter(_ base: UnsafeMutableRawPointer, precision: SampleLayout.Precision) -> (Int, Lab) -> Void {
        switch precision {
        case .uInt8:
            let p = base.assumingMemoryBound(to: UInt8.self)
            return { i, lab in p[i] = UInt8(lab.x); p[i + 1] = UInt8(lab.y); p[i + 2] = UInt8(lab.z) }
        case .uInt16:
            let p = base.assumingMemoryBound(to: UInt16.self)
            return { i, lab in p[i] = UInt16(lab.x); p[i + 1] = UInt16(lab.y); p[i + 2] = UInt16(lab.z) }
        case .float32:
            let p = base.assumingMemoryBound(to: Float.self)
            return { i, lab in p[i] = Float(lab.x); p[i + 1] = Float(lab.y); p[i + 2] = Float(lab.z) }
        }
    }
}
