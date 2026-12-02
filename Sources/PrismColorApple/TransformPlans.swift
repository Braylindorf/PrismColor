@preconcurrency import ColorSync
import CoreGraphics
import Foundation
import PrismColorCore

public enum PlanInspection: Sendable {
    case recognized(TransformPlan)
    case unsupported(String)
    public var plan: TransformPlan? {
        if case .recognized(let p) = self { return p }
        return nil
    }
}

extension ColorConversion {
    /// Returns a diagnostic with a nil plan when the linked transform cannot be represented.
    public func inspectPlan(linearDisplayP3: Bool = false) -> PlanInspection {
        do {
            if let owned = ownedBatch?.reference {
                if !linearDisplayP3 { return .recognized(try owned.devicePlan()) }
                try requireDisplayP3()
                return .recognized(try owned.linearRGBPlan())
            }
            if linearDisplayP3 && isLinkedDisplayP3Identity {
                let stages = try Self.displayP3IdentityCurves.get().enumerated().map { channel, curve in
                    TransformStage.parametric(channel: channel, curve: curve, signedReflection: true)
                }
                return .recognized(try TransformPlan(inputs: inputChannels, stages: stages))
            }
            guard let transform = directTransform,
                let raw = ColorSyncTransformCopyProperty(
                    transform,
                    kColorSyncTransformFullConversionData.takeUnretainedValue(), nil)?.takeRetainedValue()
                    as? [[String: Any]],
                raw.count <= 1024
            else { throw ColorError("Expected a linked ColorSync stage sequence.") }
            var width = inputChannels
            var stages = [TransformStage]()
            // A neutral gray link has one signed decoder, the gray expansion, then three P3 encoders.
            let grayToP3 = linearDisplayP3 && destination.digest == Self.displayP3?.digest
                && source.colorModel == .gray && source.profile.pcs == "XYZ " && raw.count == 5
            for (i, row) in raw.enumerated() {
                do {
                    let allowOneChannelInputMatrix = if grayToP3, i == 1, case .parametric(0, _, true)? = stages.first {
                        true
                    } else {
                        false
                    }
                    try Self.decode(
                        row, width: &width, stages: &stages, boundedInk: linearDisplayP3 && source.colorModel == .cmyk,
                        allowOneChannelInputMatrix: allowOneChannelInputMatrix)
                } catch { throw ColorError("Stage \(i): \(error.localizedDescription)") }
            }
            guard width == outputChannels else { throw ColorError("Unexpected final channel count.") }
            if linearDisplayP3 {
                try requireDisplayP3()
                _ = try Self.displayCurves(stages.suffix(3))
                stages.removeLast(3)
            }
            if forcesZeroInk { stages.append(.zeroInk(channels: inputChannels)) }
            return .recognized(try TransformPlan(inputs: inputChannels, stages: stages))
        } catch { return .unsupported(error.localizedDescription) }
    }

    private static let displayP3 = try? AppleProfile.colorSyncNamed(kColorSyncDisplayP3Profile.takeUnretainedValue()).profile

    private var isLinkedDisplayP3Identity: Bool {
        directTransform != nil && source.digest == destination.digest && destination.digest == Self.displayP3?.digest
    }

    // The exact profile match cancels the PCS round trip, including any white and black adjustments.
    // These curves come from the same ICC bytes as both endpoints.
    private static let displayP3IdentityCurves = Result {
        let expected = [2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045]
        return try ["rTRC", "gTRC", "bTRC"].map { tag in
            guard case .parametric(let curve)? = displayP3?.toneCurves[tag],
                matchesDisplayCurve(curve, type: 3, expected: expected)
            else {
                throw ColorError("Missing Display P3 source transfer.", reason: .unsupportedConversion)
            }
            return curve
        }
    }

    private func requireDisplayP3() throws {
        guard destination.digest == Self.displayP3?.digest else {
            throw ColorError("Expected Display P3 destination.", reason: .unsupportedConversion)
        }
    }

    private static func matchesDisplayCurve(_ curve: ParametricCurve, type: Int, expected: [Double]) -> Bool {
        curve.type == type && zip(curve.parameters, expected).allSatisfy { abs($0 - $1) < 0.00001 }
    }

    private static func displayCurves(_ stages: ArraySlice<TransformStage>) throws -> [ParametricCurve] {
        guard stages.count == 3 else {
            throw ColorError("Missing terminal Display P3 transfer.", reason: .unsupportedConversion)
        }
        let expected = [1.0 / 2.4, 1.137119, 0, 12.92, 0.003130805, -0.055, 0]
        return try stages.enumerated().map { i, stage in
            guard case .parametric(let c, let curve, true) = stage, c == i,
                matchesDisplayCurve(curve, type: 4, expected: expected)
            else {
                throw ColorError("Missing terminal Display P3 transfer.", reason: .unsupportedConversion)
            }
            return curve
        }
    }

    /// Evaluates straight device channels as extended linear Display P3.
    /// Owned transforms stop before the destination shapers. Linked Display P3 identity transforms
    /// decode the profile's own TRCs. Other linked transforms with a recognized terminal transfer
    /// invert that transfer on the unbounded Float result.
    /// Throws for other destinations or split platform transforms.
    public func linearDisplayP3(_ sample: SIMD4<Double>) throws -> XYZ {
        try requireDisplayP3()
        if let owned = ownedBatch?.reference { return try owned.linearRGB(sample) }
        if isLinkedDisplayP3Identity {
            let curves = try Self.displayP3IdentityCurves.get()
            var result = XYZ.zero
            for c in 0..<3 {
                result[c] = copysign(TransferFunction.parametric(curves[c]).decode(abs(sample[c])), sample[c])
            }
            return result
        }
        let curves = try cachedDisplayCurves.withLock { cache in
            if let cache { return try cache.get() }
            let result = Result<[ParametricCurve], ColorError> { () throws(ColorError) in
                guard let transform = directTransform,
                    let raw = ColorSyncTransformCopyProperty(
                        transform, kColorSyncTransformFullConversionData.takeUnretainedValue(), nil)?
                        .takeRetainedValue() as? [[String: Any]],
                    (3...1024).contains(raw.count)
                else { throw ColorError("Expected a linked ColorSync stage sequence.", reason: .unsupportedConversion) }
                var width = 3
                var stages = [TransformStage]()
                do {
                    for row in raw.suffix(3) {
                        try Self.decode(row, width: &width, stages: &stages, boundedInk: false)
                    }
                    return try Self.displayCurves(stages[...])
                } catch {
                    throw ColorError(error.localizedDescription, reason: .unsupportedConversion)
                }
            }
            cache = result
            return try result.get()
        }
        let encoded = try convert((0..<inputChannels).map { Float(sample[$0]) })
        var result = XYZ.zero
        for c in 0..<3 {
            let value = Double(encoded[c])
            let magnitude = TransferFunction.parametric(curves[c]).encode(abs(value))
            result[c] = magnitude * (value.sign == .minus ? -1 : 1)
        }
        return result
    }

    internal static func decode(
        _ raw: [String: Any], width: inout Int, stages: inout [TransformStage], boundedInk: Bool,
        allowOneChannelInputMatrix: Bool = false
    ) throws {
        let prefix = "com.apple.cmm."
        guard raw.keys.allSatisfy({ $0.hasPrefix(prefix) }) else { throw ColorError("Unknown stage namespace.") }
        let row = Dictionary(uniqueKeysWithValues: raw.map { (String($0.key.dropFirst(prefix.count)), $0.value) })
        let metadata: Set<String> = ["CodeFragmentMD5", "CodeFragmentType", "ProfileSequnce", "FixedPointRange"]
        func allow(_ keys: Set<String>) throws {
            let unknown = Set(row.keys).subtracting(metadata.union(keys))
            guard unknown.isEmpty else { throw ColorError("Unrecognized stage keys \(unknown.sorted()).") }
        }
        func flag(_ name: String) throws -> Bool? {
            guard let raw = row[name] else { return nil }
            guard let value = raw as? NSNumber, value == 0 || value == 1 else {
                throw ColorError("Invalid Boolean field " + name + ".")
            }
            return value.boolValue
        }
        if let data = row["ND-LUT"] as? Data {
            try allow([
                "3D-LUT", "ND-LUT", "InputChannels", "OutputChannels", "GridPointCount", "NxMLUTFormat",
                "FunctionDoesInputClamp",
            ])
            guard row["InputChannels"] as? Int == width, row["NxMLUTFormat"] as? Int == 0,
                try flag("FunctionDoesInputClamp") == true,
                let n = row["GridPointCount"] as? Int, let outputs = row["OutputChannels"] as? Int
            else { throw ColorError("Unsupported ND-LUT format.") }
            stages.append(
                .lookup(try LookupTable(grid: Array(repeating: n, count: width), outputs: outputs, data: data)))
            width = outputs
        } else if let rows = row["Matrix"] as? [[Float]] {
            try allow(["Matrix", "BPC", "OneChannelActiveMatrix", "OneChannelInputMatrix"])
            let oneChannelInput = try flag("OneChannelInputMatrix") == true
            guard rows.count == 3, rows.allSatisfy({ $0.count == 4 && $0.allSatisfy(\.isFinite) }),
                try flag("OneChannelActiveMatrix") != true,
                oneChannelInput
                    ? allowOneChannelInputMatrix && width == 1 && row["BPC"] == nil
                        && rows.allSatisfy({ $0 == [1, 0, 0, 0] })
                    : width == 3
            else {
                throw ColorError("Unsupported matrix dimensions or flags.")
            }
            if oneChannelInput {
                // Each row reads the gray lane through the first coefficient.
                stages.append(.channels([0, 0, 0]))
                width = 3
            }
            stages.append(.matrix(SIMD4(rows[0]), SIMD4(rows[1]), SIMD4(rows[2])))
            if row["BPC"] != nil {
                guard let black = row["BPC"] as? [Float], black.count == 2, black.allSatisfy(\.isFinite) else {
                    throw ColorError("Unsupported black point matrix.")
                }
                stages.append(.clampNegative)
            }
        } else {
            guard let c = row["ChannelID"] as? Int, (0..<width).contains(c),
                row["ChannelsInStageCount"] as? Int == width
            else { throw ColorError("Unrecognized channel stage.") }
            if let data = row["1D-LUT"] as? Data {
                var keys: Set<String> = [
                    "ChannelID", "ChannelsInStageCount", "1D-LUT", "GridPointCount", "FunctionDoesInputClamp",
                    "GammaID", "PureGammaOriginalTRC",
                ]
                // Chroma feeds normalized inks. The extended-range boundary lines and sign reflection
                // cannot run on an untouched input channel in [0,1].
                let initialInk =
                    boundedInk
                    && stages.allSatisfy {
                        if case .sampled(let previous, _) = $0 { return previous != c }
                        return false
                    }
                if initialInk {
                    keys.formUnion(["FunctionDoesSignedReflection", "FunctionNegBoundary", "FunctionPosBoundary"])
                }
                try allow(keys)
                guard let n = row["GridPointCount"] as? Int, (2...65536).contains(n), data.count == n * 4,
                    try flag("FunctionDoesInputClamp") != false
                else { throw ColorError("Invalid sampled curve.") }
                let values = data.withUnsafeBytes { bytes in
                    (0..<n).map { bytes.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self) }
                }
                stages.append(.sampled(channel: c, samples: values))
            } else {
                guard let type = (0...4).first(where: { row["ParamCurve" + String($0)] != nil }) else {
                    throw ColorError("Unknown channel operation.")
                }
                let key = "ParamCurve" + String(type)
                try allow([
                    "ChannelID", "ChannelsInStageCount", key, "FunctionDoesSignedReflection", "GammaID",
                    "PureGammaOriginalTRC",
                ])
                guard let p = row[key] as? [Float], p.count == 7, p.allSatisfy(\.isFinite) else {
                    throw ColorError("Unsupported parametric curve.")
                }
                let curve = try ParametricCurve(
                    type: type, parameters: p.prefix([1, 3, 4, 5, 7][type]).map(Double.init))
                stages.append(
                    .parametric(
                        channel: c, curve: curve, signedReflection: try flag("FunctionDoesSignedReflection") ?? false))
            }
        }
    }
}
