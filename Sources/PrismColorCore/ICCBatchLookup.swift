import Foundation
import simd

extension ICCLookup {
    var preparesGrid: Bool {
        [1, 3, 4].contains(inputs) && (outputStart - gridStart) / outputs <= 1_048_576
    }

    /// Predecode bounded tables once. Large valid profiles retain the byte-backed evaluator.
    func operations() -> [ICCBatch.Operation] {
        let nodeCount = (outputStart - gridStart) / outputs
        guard preparesGrid else { return [ICCBatch.map { self.evaluate($0) }] }
        var ops = [ICCBatch.Operation]()
        if let matrix { ops.append(ICCBatch.map { SIMD4(matrix * $0.xyz, $0.w) }) }
        func shapers(_ start: Int, _ count: Int, _ channels: Int) -> ICCBatch.Operation {
            let segments = (0..<count * channels).map { i in
                let lo = value(start + i)
                let next = (i + 1).isMultiple(of: count) ? lo : value(start + i + 1)
                return SIMD2(lo, next - lo)
            }
            return { block in
                segments.withUnsafeBufferPointer { values in
                    for i in block.indices {
                        let p = simd_clamp(block[i], .zero, .one) * Double(count - 1)
                        func sample(_ c: Int) -> Double {
                            let k = min(Int(p[c]), count - 2)
                            let segment = values[c * count + k]
                            return segment.x + segment.y * (p[c] - Double(k))
                        }
                        block[i] = [
                            sample(0), channels >= 3 ? sample(1) : 0,
                            channels >= 3 ? sample(2) : 0, channels == 4 ? sample(3) : 0,
                        ]
                    }
                }
            }
        }
        ops.append(shapers(0, inputCount, inputs))
        var nodes = [ICCSample](repeating: .zero, count: nodeCount)
        for i in nodes.indices {
            for c in 0..<outputs { nodes[i][c] = value(gridStart + i * outputs + c) }
        }
        let table = nodes
        let n = grid
        let dims = inputs
        ops.append { block in
            table.withUnsafeBufferPointer { data in
                guard let ptr = data.baseAddress else { return }
                // The validated grid extent bounds every offset, including the upper corner.
                for i in block.indices {
                    let p = block[i] * Double(n - 1)
                    let low = simd_min(p.rounded(.down), ICCSample(repeating: Double(n - 2)))
                    let f = p - low
                    let base: Int
                    switch dims {
                    case 1: base = Int(low.x)
                    case 3: base = (Int(low.x) * n + Int(low.y)) * n + Int(low.z)
                    default: base = ((Int(low.x) * n + Int(low.y)) * n + Int(low.z)) * n + Int(low.w)
                    }
                    let origin = ptr + base
                    if dims == 1 {
                        block[i] = origin[0] * (1 - f.x) + origin[1] * f.x
                        continue
                    }
                    let stride = dims == 4 ? n : 1
                    let a = n * n * stride
                    let b = n * stride
                    // Keep the scalar reference's corner and weight multiplication order.
                    func slice(_ offset: Int, _ k: Double, _ v: inout ICCSample) {
                        let row = origin + offset
                        let xy00 = (1 - f.x) * (1 - f.y)
                        let xy10 = f.x * (1 - f.y)
                        let xy01 = (1 - f.x) * f.y
                        let xy11 = f.x * f.y
                        v += row[0] * ((xy00 * (1 - f.z)) * k)
                        v += row[a] * ((xy10 * (1 - f.z)) * k)
                        v += row[b] * ((xy01 * (1 - f.z)) * k)
                        v += row[a + b] * ((xy11 * (1 - f.z)) * k)
                        v += row[stride] * ((xy00 * f.z) * k)
                        v += row[a + stride] * ((xy10 * f.z) * k)
                        v += row[b + stride] * ((xy01 * f.z) * k)
                        v += row[a + b + stride] * ((xy11 * f.z) * k)
                    }
                    var result = ICCSample.zero
                    slice(0, dims == 3 ? 1 : 1 - f.w, &result)
                    if dims == 4 { slice(1, f.w, &result) }
                    block[i] = result
                }
            }
        }
        // With two endpoint entries, interpolating [0, 1] is exactly a unit clamp.
        let unitOutput =
            outputCount == 2
            && (0..<outputs).allSatisfy {
                value(outputStart + $0 * 2) == 0 && value(outputStart + $0 * 2 + 1) == 1
            }
        if unitOutput {
            ops.append(ICCBatch.map { simd_clamp($0, .zero, .one) })
        } else {
            ops.append(shapers(outputStart, outputCount, outputs))
        }
        return ops
    }
}
