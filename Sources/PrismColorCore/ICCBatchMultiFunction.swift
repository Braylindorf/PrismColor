import Foundation
import simd

extension ICCMultiFunction {
    func operations() -> [ICCBatch.Operation] {
        stages.enumerated().flatMap { index, stage -> [ICCBatch.Operation] in
            switch stage {
            case .matrix(let matrix, let offset):
                return [ICCBatch.map { ICCSample(simd_clamp(matrix * $0.xyz + offset, .zero, .one), 0) }]
            case .curves(let curves):
                return curves.enumerated().compactMap { channel, curve in
                    // Every preceding multi-function stage has already bounded its result.
                    if case .identity = curve {
                        if index != 0 { return nil }
                        return ICCBatch.map { sample in
                            var x = sample
                            x[channel] = min(1, max(0, x[channel]))
                            return x
                        }
                    }
                    if index != 0, case .gamma(2) = curve {
                        return ICCBatch.map { sample in
                            var x = sample
                            x[channel] = sample[channel] * sample[channel]
                            return x
                        }
                    }
                    if index != 0, case .parametric(let p) = curve, (1...2).contains(p.type), p.parameters[0] == 1 {
                        let a = p.parameters[1], b = p.parameters[2]
                        let threshold = -b / a
                        let offset = p.type == 2 ? p.parameters[3] : 0
                        return ICCBatch.map { sample in
                            var x = sample
                            let value = x[channel] < threshold ? offset : max(0, a*x[channel]+b) + offset
                            x[channel] = min(1, max(0, value))
                            return x
                        }
                    }
                    return ICCBatch.map { sample in
                        var x = sample
                        x[channel] = min(1, max(0, curve.apply(x[channel], inverse: false)))
                        return x
                    }
                }
            case .clut(let grid) where grid.nodes <= 1_048_576:
                let nodes = (0..<grid.nodes).map(grid.node)
                return [{ block in
                    nodes.withUnsafeBufferPointer { data in
                        for i in block.indices { block[i] = grid.interpolate(block[i]) { data[$0] } }
                    }
                }]
            default: return [ICCBatch.map(stage.apply)]
            }
        }
    }
}
