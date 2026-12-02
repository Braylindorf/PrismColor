import Accelerate
import Foundation
import simd

/// Immutable block operations. Resolve leg types and table storage outside the pixel loop.
package struct ICCBatch: Sendable {
    typealias Block = UnsafeMutableBufferPointer<SIMD4<Double>>
    typealias Operation = @Sendable (Block) -> Void
    private let operations: [Operation]
    private let afterInputCurves: Int
    private let inputWords: [[Double]]
    private let inputBytes: [[Double]]
    /// Conservative footprint of prepared numeric tables for the conversion cache.
    package let tableBytes: Int
    package let reference: ICCConversion

    package init(_ reference: ICCConversion) {
        self.reference = reference
        var ops = [Operation]()
        var words = [[Double]]()
        let extended = reference.connectsLab
        func curveOperation(_ curve: ToneCurve, channel: Int, inverse: Bool) -> Operation {
            if extended && curve.isLinearDisplayCurve { return { _ in } }
            return curve.operation(channel: channel, inverse: inverse)
        }
        func addCurves(_ curves: [ToneCurve]) {
            for (c, curve) in curves.enumerated() {
                if let previous = curves[..<c].firstIndex(of: curve) {
                    words.append(words[previous])
                } else {
                    words.append((0...65535).map { curve.apply(Double($0) / 65535, inverse: false) })
                }
            }
        }
        switch reference.input {
        case .labPCS:
            afterInputCurves = 0
            ops.append(Self.map { SIMD4(Colorimetry.xyz($0.xyz), 0) })
        case .multi(let table, let lab):
            if case .curves(let curves) = table.stages.first {
                addCurves(curves)
                words = words.map { $0.map { min(1, max(0, $0)) } }
            }
            afterInputCurves = words.count
            ops += table.operations()
            ops.append(Self.map { SIMD4(ICCProfileLeg.decodePCS($0.xyz, wide: false, lab: lab), 0) })
        case .lookup(let lut, let lab, _):
            if lut.preparesGrid && lut.matrix == nil {
                for c in 0..<lut.inputs {
                    let base = c * lut.inputCount
                    let entries = (0..<lut.inputCount).map { lut.value(base + $0) }
                    words.append(
                        (0...65535).map { code in
                            let p = (Double(code) / 65535) * Double(entries.count - 1)
                            let k = min(Int(p), entries.count - 2)
                            return entries[k] + (entries[k + 1] - entries[k]) * (p - Double(k))
                        })
                }
            }
            afterInputCurves = words.isEmpty ? 0 : 1
            ops += lut.operations()
            ops.append(Self.map { SIMD4(ICCProfileLeg.decodePCS($0.xyz, wide: lut.wide, lab: lab), 0) })
        case .matrix(let m, let curves):
            addCurves(curves)
            afterInputCurves = curves.count
            for (c, curve) in curves.enumerated() {
                ops.append(curveOperation(curve, channel: c, inverse: false))
            }
            ops.append(Self.map { SIMD4(m * $0.xyz, 0) })
        case .gray(let curve, let lab):
            addCurves([curve])
            afterInputCurves = 1
            ops.append(curveOperation(curve, channel: 0, inverse: false))
            ops.append(
                Self.map { SIMD4(lab ? Colorimetry.xyz([$0.x * 100, 0, 0]) : Colorimetry.d50 * $0.x, 0) })
        }
        let scale = reference.scale
        let offset = reference.offset
        if scale != .one || offset != .zero {
            ops.append(Self.map { SIMD4($0.xyz * scale + offset, 0) })
        }
        if reference.boundXYZ { ops.append(Self.map { simd_max(.zero, $0) }) }
        switch reference.output {
        case .labPCS:
            ops.append(Self.map { SIMD4(Colorimetry.lab($0.xyz), 0) })
        case .multi(let table, let lab):
            ops.append(Self.map { ICCProfileLeg.encodePCS($0.xyz, wide: false, lab: lab, policy: .specification) })
            ops += table.operations()
        case .lookup(let lut, let lab, let policy):
            ops.append(
                Self.map { ICCProfileLeg.encodePCS($0.xyz, wide: lut.wide, lab: lab, policy: policy) })
            ops += lut.operations()
        case .matrix(let m, let curves):
            ops.append(Self.map { SIMD4(m * $0.xyz, 0) })
            for (c, curve) in curves.enumerated() {
                ops.append(curveOperation(curve, channel: c, inverse: true))
            }
        case .gray(let curve, let lab):
            ops.append(Self.map { [lab ? Colorimetry.lab($0.xyz).x / 100 : $0.y, 0, 0, 0] })
            ops.append(curveOperation(curve, channel: 0, inverse: true))
        }
        inputWords = words
        inputBytes = words.map { table in (0...255).map { table[$0 * 257] } }
        func preparedBytes(_ leg: ICCProfileLeg, inverse: Bool) -> Int {
            switch leg {
            case .labPCS: return 0
            case .multi(let table, _):
                return table.stages.reduce(0) { bytes, stage in
                    if case .clut(let grid) = stage, grid.nodes <= 1_048_576 {
                        return bytes + grid.nodes * MemoryLayout<ICCSample>.stride
                    }
                    if case .curves(let curves) = stage {
                        return bytes + curves.reduce(0) { sum, curve in
                            if case .sampled(let t) = curve { return sum + 2 * t.count }
                            return sum
                        }
                    }
                    return bytes
                }
            case .lookup(let lut, _, _):
                guard lut.preparesGrid else { return 0 }
                let nodes = (lut.outputStart - lut.gridStart) / lut.outputs
                let shapers = lut.inputs * lut.inputCount + lut.outputs * lut.outputCount
                return nodes * MemoryLayout<ICCSample>.stride + shapers * MemoryLayout<SIMD2<Double>>.stride
            case .matrix(_, let curves): return curves.reduce(0) { $0 + inverseBytes($1) }
            case .gray(let curve, _): return inverseBytes(curve)
            }
            func inverseBytes(_ curve: ToneCurve) -> Int {
                guard inverse, case .sampled(let table) = curve, table.count <= 65536 else { return 0 }
                return 65536 * MemoryLayout<Int32>.stride + table.count * MemoryLayout<Double>.stride
            }
        }
        tableBytes =
            words.count * (65536 + 256) * MemoryLayout<Double>.stride
            + preparedBytes(reference.input, inverse: false) + preparedBytes(reference.output, inverse: true)
        operations = ops
    }

    /// Decode packed integer input shapers by exact code. The Float path uses the original curves.
    package func applyInteger(
        _ src: UnsafePointer<UInt8>, channels: Int, block: UnsafeMutableBufferPointer<SIMD4<Double>>
    ) {
        decodeIntegers(src, channels: channels, block: block)
    }

    package func applyInteger(
        _ src: UnsafePointer<UInt16>, channels: Int, block: UnsafeMutableBufferPointer<SIMD4<Double>>
    ) {
        decodeIntegers(src, channels: channels, block: block)
    }

    private func decodeIntegers<T: FixedWidthInteger & UnsignedInteger>(
        _ src: UnsafePointer<T>, channels: Int, block: UnsafeMutableBufferPointer<SIMD4<Double>>
    ) {
        let tables = T.bitWidth == 8 ? inputBytes : inputWords
        if tables.isEmpty {
            for i in block.indices {
                var v = ICCSample.zero
                for c in 0..<channels { v[c] = Double(src[i * channels + c]) / Double(T.max) }
                block[i] = v
            }
            apply(block)
            return
        }
        // Four channels have independent shapers. A transformed zero can be nonzero,
        // so test the unmodified packed source when applying the paper-white rule.
        let first = tables[0]
        switch channels {
        case 1:
            for i in block.indices { block[i] = [first[Int(src[i])], 0, 0, 0] }
        case 3:
            let green = tables[1]
            let blue = tables[2]
            for i in block.indices {
                let p = src + i * 3
                block[i] = [first[Int(p[0])], green[Int(p[1])], blue[Int(p[2])], 0]
            }
        default:
            let magenta = tables[1]
            let yellow = tables[2]
            let black = tables[3]
            for i in block.indices {
                let p = src + i * 4
                block[i] = [first[Int(p[0])], magenta[Int(p[1])], yellow[Int(p[2])], black[Int(p[3])]]
            }
        }
        for op in operations.dropFirst(afterInputCurves) { op(block) }
        if reference.zeroInkChannels > 0 {
            for i in block.indices {
                let p = src + i * channels
                if (0..<channels).allSatisfy({ p[$0] == T.max }) { block[i] = .zero }
            }
        } else if let white = reference.paperWhite {
            for i in block.indices {
                let p = src + i * 4
                if p[0] | p[1] | p[2] | p[3] == 0 { block[i] = white }
            }
        }
    }

    /// Input and output occupy the leading lanes. Scratch belongs to the caller.
    package func apply(_ block: UnsafeMutableBufferPointer<SIMD4<Double>>) {
        let channels = reference.zeroInkChannels
        if let white = reference.paperWhite ?? (channels > 0 ? .zero : nil) {
            withUnsafeTemporaryAllocation(of: Int.self, capacity: block.count) { indices in
                var count = 0
                for i in block.indices {
                    let x = block[i]
                    guard channels == 0 ? x == .zero : (0..<channels).allSatisfy({ x[$0] == 1 }) else { continue }
                    indices[count] = i
                    count += 1
                }
                for op in operations { op(block) }
                for i in 0..<count { block[indices[i]] = white }
            }
        } else {
            for op in operations { op(block) }
        }
    }

    static func map(_ f: @escaping @Sendable (ICCSample) -> ICCSample) -> Operation {
        { block in for i in block.indices { block[i] = f(block[i]) } }
    }
}

extension ToneCurve {
    fileprivate func operation(channel c: Int, inverse: Bool) -> ICCBatch.Operation {
        if inverse, case .gamma(let g) = self {
            return Self.powerOperation(channel: c, exponent: 1 / g)
        }
        if inverse, case .parametric(let p) = self, p.type == 0 {
            return Self.powerOperation(channel: c, exponent: 1 / p.parameters[0])
        }
        if inverse, case .sampled(let table) = self, table.count <= 65536 {
            // Locate the bracketing knot for every possible floor ordinate. The target
            // between two integer ordinates shares its lower knot with the floor.
            let sign = table[0] > table[table.count - 1] ? -1.0 : 1.0
            let bias = sign < 0 ? 65535 : 0
            let values = table.map { sign * Double($0) }
            let last = values.count - 1
            var lower = [Int32]()
            var i = 0
            for code in 0...65535 {
                let x = min(values[last], max(values[0], Double(code - bias)))
                while i + 1 < last && (values[i + 1] < x || (values[i + 1] == x && x < values[last])) {
                    i += 1
                }
                lower.append(Int32(i))
            }
            let indices = lower
            return { block in
                for j in block.indices {
                    let device = min(1, max(0, block[j][c])) * 65535
                    let x = min(values[last], max(values[0], sign * device))
                    let k = Int(indices[Int(floor(x)) + bias])
                    let span = values[k + 1] - values[k]
                    let fraction = span == 0 ? 0 : (x - values[k]) / span
                    block[j][c] = (Double(k) + fraction) / Double(last)
                }
            }
        }
        return { block in
            for i in block.indices { block[i][c] = apply(block[i][c], inverse: inverse) }
        }
    }

    fileprivate static func powerOperation(channel c: Int, exponent: Double) -> ICCBatch.Operation {
        { block in
            withUnsafeTemporaryAllocation(of: Double.self, capacity: 2 * block.count) { scratch in
                guard let values = scratch.baseAddress else { return }
                let result = values + block.count
                for i in block.indices { values[i] = min(1, max(0, block[i][c])) }
                var n = Int32(block.count)
                var power = exponent
                vvpows(result, &power, values, &n)
                for i in block.indices {
                    let code = result[i] * 65535
                    // All 8-bit half-code boundaries are also 16-bit half-code boundaries.
                    // Resolve these rare ties with the reference libm implementation.
                    block[i][c] = abs(code - floor(code) - 0.5) < 1e-9 ? pow(values[i], exponent) : result[i]
                }
            }
        }
    }

}
