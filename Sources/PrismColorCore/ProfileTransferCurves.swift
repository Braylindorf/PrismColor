import Foundation
import Synchronization

/// Separable ICC shapers for processing light in the profile's own primaries.
/// The normalized linear values are relative to the profile's reference white.
public struct ProfileTransferCurves: Sendable {
    /// Reason a profile cannot expose independent linear-light operations.
    public enum Unavailable: Error, Equatable, Sendable {
        case unsupportedProfile
        case lookupBased
        case missingShapers
        case nonMonotone(channel: Int)
    }

    /// Integer code depth for a forward lookup table.
    public enum IntegerDepth: Sendable {
        case uInt8, uInt16
    }

    /// Direction of a separable processing plan.
    public enum Direction: Sendable {
        case decode, encode
    }

    private struct Shaper: Sendable {
        let curve: ToneCurve
        let inverse: ToneCurve
        let scale: Double
        let offset: Double
        let isLinear: Bool

        init?(_ source: ToneCurve) {
            let curve: ToneCurve
            switch source {
            case .identity:
                curve = source
            case .gamma(let g):
                guard g.isFinite, g > 0 else { return nil }
                curve = source
            case .sampled(let samples):
                guard samples.count >= 2, samples.first != samples.last else { return nil }
                let pairs = zip(samples, samples.dropFirst())
                guard pairs.allSatisfy(<=) || pairs.allSatisfy(>=) else { return nil }
                curve = source
            case .parametric(let p):
                var parameters = p.parameters
                if p.type >= 3 && parameters[4] > 0 {
                    let d = parameters[4]
                    let f = p.type == 4 ? parameters[6] : 0
                    guard parameters[3] >= 0 else { return nil }
                    if d <= 1 {
                        let upper = TransferFunction.parametric(p).decode(d)
                        guard upper >= f else { return nil }
                        // Fixed-point ICC coefficients can put the lower branch slightly above
                        // the power at the join. Preserve the black ordinate and the power branch.
                        if parameters[3] * d + f > upper {
                            parameters[3] = max(0, ((upper - f) / d).nextDown)
                        }
                    }
                }
                guard let monotone = try? ParametricCurve(type: p.type, parameters: parameters) else { return nil }
                curve = .parametric(monotone)
            }
            let a = curve.apply(0, inverse: false)
            let b = curve.apply(1, inverse: false)
            guard a.isFinite, b.isFinite, a != b, Float(a).isFinite, Float(b).isFinite else { return nil }
            self.curve = curve
            isLinear = curve.isLinearDisplayCurve
            if case .parametric(let p) = curve, a < 0 || b > 1 {
                // Normalize the inverse's ordinate domain without changing any forward samples.
                let s = 1 / (b - a)
                let t = -a * s
                let v = p.parameters
                let g = v[0]
                let factor = pow(s, 1 / g)
                let multiplier = p.type == 0 ? 1 : v[1]
                let intercept = p.type == 0 ? 0 : v[2]
                let breakpoint = p.type >= 3 ? v[4] : -intercept / multiplier
                let slope = p.type >= 3 ? v[3] : 0
                let upper = p.type == 2 ? v[3] : (p.type == 4 ? v[5] : 0)
                let lower = p.type == 2 ? v[3] : (p.type == 4 ? v[6] : 0)
                guard let adjusted = try? ParametricCurve(type: 4, parameters: [
                    g, multiplier * factor, intercept * factor, slope * s, breakpoint, upper * s + t, lower * s + t,
                ]) else { return nil }
                inverse = .parametric(adjusted)
                scale = s
                offset = t
            } else {
                inverse = curve
                scale = 1
                offset = 0
            }
        }
    }

    private let shapers: [Shaper]
    private let grayLabPCS: Bool
    private let words: [[Float]]
    private let bytes: [[Float]]

    /// Number of independent channels, 3 for RGB or 1 for gray.
    public var channels: Int { shapers.count }

    /// Inspects a matrix/TRC RGB or gray profile. Any overriding transform tag makes a profile
    /// LUT-based for this purpose. Returns the reason when separable shapers are unavailable.
    public static func resolve(_ profile: ICCProfile) -> Result<Self, Unavailable> {
        guard [.rgb, .gray].contains(profile.colorModel), profile.deviceClass.describesColorSpace else {
            return .failure(.unsupportedProfile)
        }
        if profile.tagSignatures.contains(where: { ["A2B", "B2A", "D2B", "B2D"].contains(String($0.prefix(3))) }) {
            return .failure(.lookupBased)
        }
        guard let leg = try? ICCProfileLeg(profile, forward: true, intent: .relativeColorimetric, policy: .specification) else {
            return .failure(.missingShapers)
        }
        let curves: [ToneCurve]
        let grayLabPCS: Bool
        switch leg {
        case .matrix(_, let rgb):
            curves = rgb
            grayLabPCS = false
        case .gray(let gray, let lab):
            curves = [gray]
            grayLabPCS = lab
        default: return .failure(.lookupBased)
        }
        var shapers = [Shaper]()
        var words = [[Float]]()
        var bytes = [[Float]]()
        for (channel, curve) in curves.enumerated() {
            guard let shaper = Shaper(curve) else { return .failure(.nonMonotone(channel: channel)) }
            shapers.append(shaper)
            if let previous = curves[..<channel].firstIndex(of: curve) {
                words.append(words[previous])
                bytes.append(bytes[previous])
            } else {
                let table = (0...65535).map {
                    Float(evaluate(Double($0) / 65535, shaper, grayLabPCS: grayLabPCS, direction: .decode))
                }
                words.append(table)
                bytes.append((0...255).map { table[257 * $0] })
            }
        }
        return .success(Self(shapers: shapers, grayLabPCS: grayLabPCS, words: words, bytes: bytes))
    }

    /// Decodes one normalized device code to relative linear light in the same channel.
    public func decode(_ value: Double, channel: Int) throws -> Double {
        try scalar(value, channel: channel, direction: .decode)
    }

    /// Encodes one relative linear value to a normalized device code.
    public func encode(_ value: Double, channel: Int) throws -> Double {
        try scalar(value, channel: channel, direction: .encode)
    }

    /// Gets a code-indexed Float32 table of linear light for the given channel and integer depth.
    public func decodeTable(channel: Int, depth: IntegerDepth) throws -> [Float] {
        guard shapers.indices.contains(channel) else { throw Self.invalidChannel }
        return depth == .uInt8 ? bytes[channel] : words[channel]
    }

    /// Decodes packed full-range UInt8 device codes to Float32 linear light.
    public func decode(_ input: [UInt8]) throws -> [Float] { try lookup(input, tables: bytes) }
    /// Decodes packed full-range UInt16 device codes to Float32 linear light.
    public func decode(_ input: [UInt16]) throws -> [Float] { try lookup(input, tables: words) }
    /// Decodes packed nominally normalized Float32 device values to Float32 linear light.
    public func decode(_ input: [Float]) throws -> [Float] { try evaluate(input, direction: .decode, write: Float.init) }
    /// Encodes packed Float32 linear light to full-range UInt8 device codes.
    public func encode8(_ input: [Float]) throws -> [UInt8] { try evaluate(input, direction: .encode, write: Self.code) }
    /// Encodes packed Float32 linear light to full-range UInt16 device codes.
    public func encode16(_ input: [Float]) throws -> [UInt16] { try evaluate(input, direction: .encode, write: Self.code) }
    /// Encodes packed Float32 linear light to nominally normalized Float32 device values.
    public func encode(_ input: [Float]) throws -> [Float] { try evaluate(input, direction: .encode, write: Float.init) }

    /// Compiles the shapers to the existing Metal stages. Large sampled curves may exceed Metal limits.
    public func plan(_ direction: Direction) throws -> TransformPlan {
        var stages = [TransformStage]()
        if direction == .encode && grayLabPCS {
            stages += [.channels([0, 0, 0]), .matrix(.zero, [1, 0, 0, 0], .zero),
                       .xyzToLab, .matrix([0.01, 0, 0, 0], .zero, .zero), .channels([0])]
        }
        if direction == .encode && shapers.contains(where: { $0.scale != 1 || $0.offset != 0 }) {
            if channels == 1 { stages.append(.channels([0, 0, 0])) }
            var rows = [SIMD4<Float>](repeating: .zero, count: 3)
            for c in 0..<channels {
                rows[c][c] = Float(shapers[c].scale)
                rows[c].w = Float(shapers[c].offset)
            }
            stages.append(.matrix(rows[0], rows[1], rows[2]))
            if channels == 1 { stages.append(.channels([0])) }
        }
        for (c, shaper) in shapers.enumerated() {
            if direction == .decode {
                if grayLabPCS && shaper.isLinear { stages.append(.clampUnit(channel: c)) }
                try shaper.curve.appendDecode(c, to: &stages)
            } else if grayLabPCS || !shaper.isLinear {
                stages.append(.inverseCurve(channel: c, curve: shaper.inverse))
            }
        }
        if direction == .decode && grayLabPCS {
            stages += [.channels([0, 0, 0]), .matrix([100, 0, 0, 0], .zero, .zero), .labToXYZ, .channels([1])]
        }
        return try TransformPlan(inputs: channels, stages: stages)
    }

    private static let invalidChannel = ColorError("Invalid transfer curve channel.", reason: .invalidSamples)

    private func scalar(_ value: Double, channel: Int, direction: Direction) throws -> Double {
        guard shapers.indices.contains(channel) else { throw Self.invalidChannel }
        guard value.isFinite else { throw ColorError("Expected a finite transfer sample.", reason: .invalidSamples) }
        return Self.evaluate(value, shapers[channel], grayLabPCS: grayLabPCS, direction: direction)
    }

    private static func evaluate(_ value: Double, _ shaper: Shaper, grayLabPCS: Bool, direction: Direction) -> Double {
        if !grayLabPCS && shaper.isLinear { return value }
        if direction == .decode {
            let linear = shaper.curve.apply(value, inverse: false)
            return grayLabPCS ? Colorimetry.xyz([100 * linear, 0, 0]).y : linear
        }
        let ordinate = grayLabPCS ? Colorimetry.lab(Colorimetry.d50 * value).x / 100 : value
        return shaper.inverse.apply(ordinate * shaper.scale + shaper.offset, inverse: true)
    }

    private func validate(_ count: Int) throws {
        guard count.isMultiple(of: channels) else {
            throw ColorError("Incomplete packed transfer sample.", reason: .invalidSamples)
        }
        guard count <= Int.max / MemoryLayout<Float>.stride else {
            throw ColorError("Converted buffer too large.", reason: .insufficientOutputCapacity)
        }
    }

    private func lookup<T: BinaryInteger & Sendable>(_ input: [T], tables: [[Float]]) throws -> [Float] {
        try mapPacked(input) { sample, channel in tables[channel][Int(sample)] }
    }

    private func evaluate<T: Sendable>(
        _ input: [Float], direction: Direction, write: @Sendable (Double) -> T
    ) throws -> [T] {
        try mapPacked(input) { sample, channel in
            let value = sample.isFinite ? Double(sample) : 0
            return write(Self.evaluate(value, shapers[channel], grayLabPCS: grayLabPCS, direction: direction))
        }
    }

    private func mapPacked<Input: Sendable, Output: Sendable>(
        _ input: [Input], transform: @Sendable (Input, Int) -> Output
    ) throws -> [Output] {
        try validate(input.count)
        guard !input.isEmpty else { return [] }
        let width = channels
        let blockSize = 4096 * width
        let count = input.count
        let blockCount = 1 + (count - 1) / blockSize
        return input.withUnsafeBufferPointer { input in
            Array(unsafeUninitializedCapacity: count) { output, initialized in
                guard let source = input.baseAddress, let target = output.baseAddress else { return }
                let sourceAddress = UInt(bitPattern: source)
                let targetAddress = UInt(bitPattern: target)
                @Sendable func process(_ first: Int, _ end: Int) {
                    guard let source = UnsafePointer<Input>(bitPattern: sourceAddress),
                        let target = UnsafeMutablePointer<Output>(bitPattern: targetAddress) else { return }
                    for c in 0..<width {
                        for i in stride(from: first + c, to: end, by: width) {
                            (target + i).initialize(to: transform(source[i], c))
                        }
                    }
                }
                if blockCount <= 2 {
                    process(0, count)
                } else {
                    let next = Atomic<Int>(0)
                    DispatchQueue.concurrentPerform(iterations: min(8, blockCount)) { _ in
                        while true {
                            let block = next.wrappingAdd(1, ordering: .relaxed).oldValue
                            guard block < blockCount else { break }
                            let first = block * blockSize
                            process(first, first + min(blockSize, count - first))
                        }
                    }
                }
                initialized = count
            }
        }
    }

    private static func code<T: FixedWidthInteger & UnsignedInteger>(_ value: Double) -> T {
        T((min(1, max(0, value)) * Double(T.max)).rounded())
    }
}
