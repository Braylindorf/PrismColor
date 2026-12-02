import Foundation
import simd

typealias ICCSample = SIMD4<Double>

/// ICC.1 clauses 10.10–11. Table offsets are in entries, relative to the first input table.
struct ICCLookup: Sendable {
    let inputs, outputs, grid, inputCount, outputCount: Int
    let wide: Bool
    let matrix: simd_double3x3?
    private let payload: ICCView
    let gridStart, outputStart: Int

    init(_ tag: ICCView, inputs: Int, outputs: Int, xyzInput: Bool) throws {
        try tag.require(0, 4)
        guard ["mft1", "mft2"].contains(tag.sig(0)) else {
            throw ColorError("Expected an ICC lookup table.", reason: .invalidICC)
        }
        wide = tag.sig(0) == "mft2"
        let start = wide ? 52 : 48
        try tag.require(0, start)
        grid = tag.byte(10)
        guard (1...4).contains(inputs), (1...4).contains(outputs),
            inputs == tag.byte(8), outputs == tag.byte(9), grid >= 2
        else {
            throw ColorError("ICC lookup dimensions disagree with its profile.", reason: .invalidICC)
        }
        self.inputs = inputs
        self.outputs = outputs
        inputCount = wide ? tag.u16(48) : 256
        outputCount = wide ? tag.u16(50) : 256
        guard (2...4096).contains(inputCount), (2...4096).contains(outputCount) else {
            throw ColorError("Invalid ICC one-dimensional table length.", reason: .invalidICC)
        }
        let width = wide ? 2 : 1
        let available = (tag.count - start) / width
        var entries = outputs
        for _ in 0..<inputs {
            guard entries <= available / grid else { throw ColorError("Truncated ICC lookup grid.", reason: .invalidICC) }
            entries *= grid
        }
        gridStart = inputs * inputCount
        outputStart = gridStart + entries
        let size = (outputStart + outputs * outputCount) * width
        try tag.require(start, size)
        payload = tag.slice(start, size)
        matrix =
            xyzInput
            ? simd_double3x3(
                rows: (0..<3).map { row in
                    let i = 12 + row * 12
                    return XYZ(tag.fixed(i), tag.fixed(i + 4), tag.fixed(i + 8))
                }) : nil
    }

    func word(_ i: Int) -> UInt16 {
        UInt16(wide ? payload.u16(i * 2) : payload.byte(i) * 257)
    }

    func value(_ i: Int) -> Double {
        wide ? Double(payload.u16(i * 2)) / 65535 : Double(payload.byte(i)) / 255
    }

    private func curve(_ x: Double, start: Int, count: Int) -> Double {
        let p = min(1, max(0, x)) * Double(count - 1)
        let i = min(Int(p), count - 2)
        let lo = value(start + i)
        return lo + (value(start + i + 1) - lo) * (p - Double(i))
    }

    func evaluate(_ sample: ICCSample) -> ICCSample {
        var x = sample
        if let matrix { x.xyz = matrix * x.xyz }
        var base = 0
        var fraction = ICCSample.zero
        for i in 0..<inputs {
            let p = curve(x[i], start: i * inputCount, count: inputCount) * Double(grid - 1)
            let lo = min(Int(p), grid - 2)
            base = base * grid + lo
            fraction[i] = p - Double(lo)
        }
        var result = ICCSample.zero
        for corner in 0..<(1 << inputs) {
            var displacement = 0
            var weight = 1.0
            for i in 0..<inputs {
                let high = (corner >> i) & 1
                displacement = displacement * grid + high
                weight *= high == 1 ? fraction[i] : 1 - fraction[i]
            }
            if weight == 0 { continue }
            let offset = gridStart + (base + displacement) * outputs
            for c in 0..<outputs { result[c] += weight * value(offset + c) }
        }
        for i in 0..<outputs {
            result[i] = curve(result[i], start: outputStart + i * outputCount, count: outputCount)
        }
        return result
    }
}

extension ICCSample {
    var xyz: XYZ {
        get { XYZ(x, y, z) }
        set {
            x = newValue.x
            y = newValue.y
            z = newValue.z
        }
    }
}
