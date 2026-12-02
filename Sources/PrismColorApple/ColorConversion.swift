@preconcurrency import ColorSync
import CoreGraphics
import Foundation
import PrismColorCore
import Synchronization

/// An immutable CPU transform for straight, packed color samples.
public final class ColorConversion: @unchecked Sendable {
    public let source: AppleProfile
    public let destination: AppleProfile
    public let intent: RenderingIntent
    public let options: ConversionOptions
    /// The luminance (Y, D50, 0…1) of the source's and destination's darkest neutral under `intent`.
    public let sourceBlack: Double
    public let destinationBlack: Double

    public var inputChannels: Int { source.channelCount }
    public var outputChannels: Int { destination.channelCount }

    /// The selected implementation, available before converting a batch.
    public let route: ConversionRoute

    private enum Stages {
        case owned(ICCBatch)
        case direct(ColorSyncTransform)
        /// Source → XYZ, the BPC map `xyz * scale + white * offset`, XYZ → destination.
        case compensated(toXYZ: ColorSyncTransform, fromXYZ: ColorSyncTransform, scale: Float, offset: Float)
    }
    let cachedDisplayCurves = Mutex<Result<[ParametricCurve], ColorError>?>(nil)
    private let stages: Stages
    let connectsLab: Bool
    var readsLabPCS: Bool { connectsLab && source.colorModel == .lab }
    var writesLabPCS: Bool { connectsLab && destination.colorModel == .lab }
    var ownedBatch: ICCBatch? {
        if case .owned(let batch) = stages { return batch }
        return nil
    }
    var directTransform: ColorSyncTransform? {
        if case .direct(let transform) = stages { return transform }
        return nil
    }

    /// D50, the ICC connection-space white.
    static let d50: SIMD3<Float> = [0.9642, 1, 0.8249]
    /// Colours per ColorSync call, and per parallel work item.
    static let chunk = 4096

    private init(source: AppleProfile, destination: AppleProfile, options: ConversionOptions, connectsLab: Bool) throws {
        self.connectsLab = connectsLab
        self.source = source
        self.destination = destination
        self.intent = options.intent
        let intent = options.intent
        self.options = options
        let selection = try Self.select(source.profile, destination.profile, options, connectsLab: connectsLab)
        route = selection.route
        if let owned = selection.transform {
            stages = .owned(ICCBatch(owned))
            sourceBlack = owned.sourceBlack
            destinationBlack = owned.destinationBlack
            return
        }
        let direct = try Self.transform(
            source, destination, intent, colorSyncOption: options.blackPoint == .colorSyncOption)
        if options.blackPoint == .iso18619 && intent != .absoluteColorimetric {
            let xyz = try AppleProfile.colorSyncNamed(kColorSyncGenericXYZProfile.takeUnretainedValue())
            let src = Self.blackEstimator(source, xyz: xyz)
            let dst = Self.blackEstimator(destination, xyz: xyz)
            sourceBlack = try src.source(intent: intent)
            let tags = destination.profile.tagSignatures
            let usesLookup = tags.contains("B2D" + String(intent.rawValue))
                || tags.contains("B2A" + String(intent.rawValue)) || tags.contains("B2A0")
            destinationBlack = try dst.destination(intent: intent, usesLookup: usesLookup)
            let slope = (1 - destinationBlack) / (1 - sourceBlack)
            stages = .compensated(toXYZ: try Self.transform(source, xyz, intent),
                                  fromXYZ: try Self.transform(xyz, destination, intent),
                                  scale: Float(slope), offset: Float(1 - slope))
        } else if options.blackPoint == .neutralXYZScale, intent != .absoluteColorimetric,
            source.colorModel != .xyz, source.colorModel != .lab, destination.colorModel != .xyz,
            destination.colorModel != .lab
        {
            let xyz = try AppleProfile.colorSyncNamed(kColorSyncGenericXYZProfile.takeUnretainedValue())
            let toXYZ = try Self.transform(source, xyz, intent)
            let fromXYZ = try Self.transform(xyz, destination, intent)
            let bs = try Self.blackPoint(source, intent, toXYZ: toXYZ, xyz: xyz)
            let bd = try Self.blackPoint(
                destination, intent, toXYZ: try Self.transform(destination, xyz, intent), xyz: xyz)
            sourceBlack = Double(bs)
            destinationBlack = Double(bd)
            if abs(bs - bd) > 1e-5 {
                stages = .compensated(
                    toXYZ: toXYZ, fromXYZ: fromXYZ, scale: (1 - bd) / (1 - bs), offset: (bd - bs) / (1 - bs))
            } else {
                stages = .direct(direct)
            }
        } else {
            sourceBlack = 0
            destinationBlack = 0
            stages = .direct(direct)
        }
        // Run one colour now so any lazily built state inside the transform exists before threads share it.
        let probe = [Float](repeating: 0, count: source.channelCount)
        _ = try convert(probe)
    }

    /// Inspects the selected tags and any auxiliary BPC legs without constructing a ColorSync transform.
    /// Invalid supported tags throw. A device link must be applied via DeviceLinkConversion.
    public static func preflight(
        from source: ICCProfile, to destination: ICCProfile, options: ConversionOptions = .init()
    ) throws -> ConversionRoute {
        try select(source, destination, options).route
    }

    private static func select(
        _ source: ICCProfile, _ destination: ICCProfile, _ options: ConversionOptions, connectsLab: Bool = false
    ) throws -> (route: ConversionRoute, transform: ICCConversion?) {
        if source.deviceClass == .deviceLink || destination.deviceClass == .deviceLink {
            return (.colorSyncFallback(reason: DeviceLinkConversion.reason), nil)
        }
        if options.policy != nil && [.colorSyncOption, .neutralXYZScale].contains(options.blackPoint) {
            return (.colorSyncFallback(reason: "The selected black point mode requires ColorSync."), nil)
        }
        guard let policy = options.policy ?? (options.blackPoint == .iso18619 ? .specification : nil) else {
            return (.colorSync, nil)
        }
        if options.blackPoint == .iso18619 && options.intent != .absoluteColorimetric
            && (source.colorModel == .xyz || destination.colorModel == .xyz) {
            throw ColorError("ISO 18619 defines device black for Gray, RGB, CMYK and Lab endpoints.", reason: .unsupportedConversion)
        }
        do {
            let transform = try ICCConversion(from: source, to: destination, intent: options.intent,
                                              policy: policy, compensateBlack: options.blackPoint == .iso18619,
                                              paperWhite: options.paperWhite, connectsLab: connectsLab)
            return (.owned(policy), transform)
        } catch let error as UnsupportedICCTransform {
            return (.colorSyncFallback(reason: error.reason), nil)
        }
    }

    // MARK: Converting

    /// Converts `count` colours of `inputChannels` floats each into `outputChannels` floats each.
    /// Large batches are split across cores. Values are not clamped: device values can fall slightly outside
    /// 0…1 and Lab or XYZ values use their own ranges.
    private func convert<T>(
        _ input: UnsafePointer<T>, depth: ColorSyncDataDepth, into output: UnsafeMutablePointer<Float>, count: Int
    ) throws {
        guard count > 0 else { return }
        let chunks = (count + Self.chunk - 1) / Self.chunk
        if chunks <= 2 {
            for c in 0..<chunks { try convertChunk(c, input, output, count, depth) }
            return
        }
        let failed = Atomic<Bool>(false)
        let inputAddress = UInt(bitPattern: input)
        let outputAddress = UInt(bitPattern: output)
        DispatchQueue.concurrentPerform(iterations: chunks) { c in
            guard let input = UnsafePointer<T>(bitPattern: inputAddress),
                let output = UnsafeMutablePointer<Float>(bitPattern: outputAddress)
            else { return }
            do { try convertChunk(c, input, output, count, depth) } catch { failed.store(true, ordering: .relaxed) }
        }
        if failed.load(ordering: .relaxed) {
            throw ColorError("ColorSync could not convert from \(source.name) to \(destination.name).", reason: .conversionFailed)
        }
    }

    public func convert(_ input: [Float]) throws -> [Float] { try convert(input, depth: kColorSync32BitFloat) }
    public func convert(_ input: [UInt8]) throws -> [Float] { try convert(input, depth: kColorSync8BitInteger) }
    public func convert(_ input: [UInt16]) throws -> [Float] { try convert(input, depth: kColorSync16BitInteger) }

    /// Converts packed unsigned device channels and rounds the bounded result to the nearest output code.
    public func convert8(_ input: [UInt8]) throws -> [UInt8] {
        try integerOutput(input, fallback: { try convert(input) })
    }

    /// Converts packed unsigned device channels at full UInt16 precision.
    public func convert16(_ input: [UInt16]) throws -> [UInt16] {
        try integerOutput(input, fallback: { try convert(input) })
    }

    static func code<T: FixedWidthInteger & UnsignedInteger>(_ x: Double) -> T {
        T((min(1, max(0, x)) * Double(T.max)).rounded())
    }

    private func integerOutput<T: FixedWidthInteger & UnsignedInteger>(
        _ input: [T], fallback: () throws -> [Float]
    ) throws -> [T] {
        guard case .owned = stages else { return try fallback().map { Self.code(Double($0)) } }
        guard input.count.isMultiple(of: inputChannels) else { throw ColorError("Incomplete packed device sample.", reason: .invalidSamples) }
        let count = input.count / inputChannels
        guard count <= Int.max / MemoryLayout<T>.stride / outputChannels else { throw ColorError("Converted buffer too large.", reason: .insufficientOutputCapacity) }
        let precision: SampleLayout.Precision = T.bitWidth == 8 ? .uInt8 : .uInt16
        var result = [T](repeating: 0, count: count * outputChannels)
        try input.withUnsafeBytes { src in
            try result.withUnsafeMutableBytes { dst in
                try convert(src, layout: inputLayout(precision: precision), into: dst, precision: precision)
            }
        }
        return result
    }

    /// Resolves channel count and nominal device range from the transform. Float samples may be extended.
    public func inputLayout(precision: SampleLayout.Precision) -> SampleLayout {
        SampleLayout(channels: inputChannels, precision: precision)
    }

    /// Converts tightly packed, native-endian, unassociated color channels. The nominal device range is
    /// normalized; extended Float samples pass through unchanged. Integer codes span the full bit depth.
    public func convert(_ bytes: UnsafeRawBufferPointer, layout: SampleLayout) throws -> [Float] {
        guard layout.channels == inputChannels, layout.range == 0...1 else {
            throw ColorError("ColorSync requires \(inputChannels) channels in its native normalized encoding.", reason: .invalidSamples)
        }
        func convertBytes<T>(_ type: T.Type, depth: ColorSyncDataDepth) throws -> [Float] {
            guard bytes.count.isMultiple(of: MemoryLayout<T>.stride * inputChannels) else {
                throw ColorError("Truncated packed color samples.", reason: .invalidSamples)
            }
            guard let base = bytes.baseAddress, !bytes.isEmpty else { return [] }
            guard Int(bitPattern: base).isMultiple(of: MemoryLayout<T>.alignment) else {
                throw ColorError("Misaligned packed color samples.", reason: .invalidSamples)
            }
            return try convertBuffer(
                base.assumingMemoryBound(to: T.self), elements: bytes.count / MemoryLayout<T>.stride, depth: depth)
        }
        switch layout.precision {
        case .uInt8: return try convertBytes(UInt8.self, depth: kColorSync8BitInteger)
        case .uInt16: return try convertBytes(UInt16.self, depth: kColorSync16BitInteger)
        case .float32: return try convertBytes(Float.self, depth: kColorSync32BitFloat)
        }
    }

    private func convert<T>(_ input: [T], depth: ColorSyncDataDepth) throws -> [Float] {
        try input.withUnsafeBufferPointer { buffer in
            guard let src = buffer.baseAddress, !buffer.isEmpty else { return [] }
            return try convertBuffer(src, elements: input.count, depth: depth)
        }
    }

    private func convertBuffer<T>(_ src: UnsafePointer<T>, elements: Int, depth: ColorSyncDataDepth) throws -> [Float] {
        guard elements.isMultiple(of: inputChannels) else {
            throw ColorError("Expected complete \(source.colorModel.displayName) samples.", reason: .invalidSamples)
        }
        let count = elements / inputChannels
        guard count <= Int.max / MemoryLayout<Float>.stride / outputChannels else {
            throw ColorError("Converted buffer too large.", reason: .insufficientOutputCapacity)
        }
        var result = [Float](repeating: 0, count: count * outputChannels)
        try result.withUnsafeMutableBufferPointer { buffer in
            guard let dst = buffer.baseAddress else { return }
            if case .owned = stages {
                let precision: SampleLayout.Precision = depth == kColorSync8BitInteger ? .uInt8
                    : depth == kColorSync16BitInteger ? .uInt16 : .float32
                try convert(UnsafeRawBufferPointer(start: src, count: elements * MemoryLayout<T>.stride),
                            layout: inputLayout(precision: precision), into: UnsafeMutableRawBufferPointer(buffer),
                            precision: .float32)
            } else {
                try convert(src, depth: depth, into: dst, count: count)
            }
        }
        return result
    }

    func convertChunk<T>(
        _ c: Int, _ input: UnsafePointer<T>, _ output: UnsafeMutablePointer<Float>, _ count: Int,
        _ depth: ColorSyncDataDepth
    ) throws {
        let start = c * Self.chunk
        let n = min(Self.chunk, count - start)
        let src = input + start * inputChannels
        let dst = output + start * outputChannels
        switch stages {
        case .owned(let owned):
            let precision: SampleLayout.Precision = depth == kColorSync8BitInteger ? .uInt8
                : depth == kColorSync16BitInteger ? .uInt16 : .float32
            Self.runOwned(owned, n, UnsafeRawPointer(src), inputChannels, precision,
                          UnsafeMutableRawPointer(dst), outputChannels, .float32)
        case .direct(let transform):
            try Self.run(transform, n, src, inputChannels, dst, outputChannels, depth)
        case .compensated(let toXYZ, let fromXYZ, let scale, let offset):
            try withUnsafeTemporaryAllocation(of: Float.self, capacity: n * 3) { xyz in
                guard let p = xyz.baseAddress else { return }
                try Self.run(toXYZ, n, src, inputChannels, p, 3, depth)
                let w = Self.d50 * offset
                for i in 0..<n {
                    p[i * 3] = p[i * 3] * scale + w.x
                    p[i * 3 + 1] = p[i * 3 + 1] * scale + w.y
                    p[i * 3 + 2] = p[i * 3 + 2] * scale + w.z
                }
                try Self.run(fromXYZ, n, UnsafePointer(p), 3, dst, outputChannels)
            }
        }
        if forcesZeroInk {
            func clearWhite<S: Equatable>(_ type: S.Type, white: S) {
                let samples = UnsafeRawPointer(src).assumingMemoryBound(to: S.self)
                for i in 0..<n {
                    let p = samples + i * inputChannels
                    if (0..<inputChannels).allSatisfy({ p[$0] == white }) {
                        for c in 0..<4 { dst[4*i+c] = 0 }
                    }
                }
            }
            if depth == kColorSync8BitInteger { clearWhite(UInt8.self, white: .max) }
            else if depth == kColorSync16BitInteger { clearWhite(UInt16.self, white: .max) }
            else { clearWhite(Float.self, white: 1) }
        }
    }

    var forcesZeroInk: Bool {
        options.paperWhite == .zeroInk && destination.colorModel == .cmyk && [.rgb, .gray].contains(source.colorModel)
    }

    /// Whether ColorSync reads integer samples correctly when it writes `Float`. Before macOS 27 it returns wrong
    /// values for that combination, or fails.
    static var readsIntegersIntoFloat: Bool {
        if #available(macOS 27, *) { true } else { false }
    }

    /// Converts `n` pixels of `T`, which is `UInt8`, `UInt16` or `Float` as `depth` says.
    static func run<T>(
        _ transform: ColorSyncTransform, _ n: Int, _ src: UnsafePointer<T>, _ srcChannels: Int,
        _ dst: UnsafeMutablePointer<Float>, _ dstChannels: Int, _ depth: ColorSyncDataDepth = kColorSync32BitFloat,
        readsIntegers: Bool = readsIntegersIntoFloat
    ) throws {
        if depth != kColorSync32BitFloat, !readsIntegers {
            let count = n * srcChannels
            return try withUnsafeTemporaryAllocation(of: Float.self, capacity: count) { samples in
                guard let p = samples.baseAddress else { return }
                let raw = UnsafeRawPointer(src)
                if depth == kColorSync8BitInteger {
                    let codes = raw.assumingMemoryBound(to: UInt8.self)
                    for i in 0..<count { p[i] = Float(codes[i]) / 255 }
                } else {
                    let codes = raw.assumingMemoryBound(to: UInt16.self)
                    for i in 0..<count { p[i] = Float(codes[i]) / 65535 }
                }
                try run(transform, n, UnsafePointer(p), srcChannels, dst, dstChannels)
            }
        }
        let stride = MemoryLayout<Float>.stride
        let ok = ColorSyncTransformConvert(
            transform, n, 1, dst, kColorSync32BitFloat, 0, n * dstChannels * stride,
            src, depth, 0, n * srcChannels * MemoryLayout<T>.stride, nil)
        guard ok else { throw ColorError("ColorSync rejected the colour data.", reason: .conversionFailed) }
    }

    // MARK: Building

    static func transform(
        _ a: AppleProfile, _ b: AppleProfile, _ intent: RenderingIntent, colorSyncOption: Bool = false
    ) throws -> ColorSyncTransform {
        func key(_ k: Unmanaged<CFString>?) -> String { k?.takeUnretainedValue() as String? ?? "" }
        let intentValue: Unmanaged<CFString>? =
            switch intent {
            case .perceptual: kColorSyncRenderingIntentPerceptual
            case .relativeColorimetric: kColorSyncRenderingIntentRelative
            case .saturation: kColorSyncRenderingIntentSaturation
            case .absoluteColorimetric: kColorSyncRenderingIntentAbsolute
            }
        let sequence: [[String: Any]] = [(a, kColorSyncTransformDeviceToPCS), (b, kColorSyncTransformPCSToDevice)].map {
            [
                key(kColorSyncProfile): $0.0.syncProfile, key(kColorSyncTransformTag): key($0.1),
                key(kColorSyncRenderingIntent): key(intentValue),
                key(kColorSyncBlackPointCompensation): colorSyncOption,
            ]
        }
        guard let made = ColorSyncTransformCreate(sequence as CFArray, nil)?.takeRetainedValue() else {
            throw ColorError("Cannot create transform from \(a.name) to \(b.name).", reason: .transformCreationFailed)
        }
        return made
    }

    /// The darkest neutral `profile` reaches under `intent`, as D50 luminance: the connection-space black sent
    /// to the device (which clips to the deepest colour it can make) and measured back.
    private static func blackPoint(
        _ profile: AppleProfile, _ intent: RenderingIntent, toXYZ: ColorSyncTransform,
        xyz: AppleProfile
    ) throws -> Float {
        let fromXYZ = try transform(xyz, profile, intent)
        var device = [Float](repeating: 0, count: profile.channelCount)
        var measured: [Float] = [0, 0, 0]
        let black: [Float] = [0, 0, 0]
        try black.withUnsafeBufferPointer { b in
            try device.withUnsafeMutableBufferPointer { d in
                try run(fromXYZ, 1, b.baseAddress!, 3, d.baseAddress!, profile.channelCount)
            }
        }
        device = device.map { min(max($0, 0), 1) }
        try device.withUnsafeBufferPointer { d in
            try measured.withUnsafeMutableBufferPointer { m in
                try run(toXYZ, 1, d.baseAddress!, profile.channelCount, m.baseAddress!, 3)
            }
        }
        return min(max(measured[1], 0), 0.5)
    }

    // MARK: Cache

    private struct Key: Hashable {
        var source: String, destination: String, options: ConversionOptions, connectsLab: Bool
    }
    private static let cache = Mutex<[Key: ColorConversion]>([:])
    private static let cacheLimit = 64
    private static let builds = Atomic<Int>(0)

    /// How many conversions have been built since launch; a cache hit does not count. For tests and diagnostics.
    public static var buildCount: Int { builds.load(ordering: .relaxed) }

    /// The conversion from `source` to `destination`, built once per profile pair, intent and black-point setting.
    public static func make(
        from source: AppleProfile, to destination: AppleProfile, options: ConversionOptions = .init()
    ) throws -> ColorConversion {
        try make(from: source, to: destination, options: options, connectsLab: false)
    }

    static func make(
        from source: AppleProfile, to destination: AppleProfile, options: ConversionOptions, connectsLab: Bool
    ) throws -> ColorConversion {
        let key = Key(source: source.digest, destination: destination.digest, options: options, connectsLab: connectsLab)
        if let hit = cache.withLock({ $0[key] }) { return hit }
        let made = try ColorConversion(source: source, destination: destination, options: options, connectsLab: connectsLab)
        return cache.withLock { cache in
            if let raced = cache[key] { return raced }
            let tableBudget = 128 * 1024 * 1024
            let bytes = made.ownedBatch?.tableBytes ?? 0
            let exceedsBudget = bytes > 0 && cache.values.reduce(bytes) {
                $0 + ($1.ownedBatch?.tableBytes ?? 0)
            } > tableBudget
            if cache.count >= cacheLimit || exceedsBudget {
                cache.removeAll(keepingCapacity: true)
            }
            cache[key] = made
            builds.add(1, ordering: .relaxed)
            return made
        }
    }
}

extension ColorConversion: ProfileBatchConversion {
    public var sourceProfile: ICCProfile { source.profile }
    public var destinationProfile: ICCProfile { destination.profile }
}
