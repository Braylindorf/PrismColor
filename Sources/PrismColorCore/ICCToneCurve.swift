import Foundation

extension ToneCurve {
    func apply(_ value: Double, inverse: Bool) -> Double {
        let x = min(1, max(0, value))
        switch self {
        case .identity: return x
        case .gamma(let g): return pow(x, inverse ? 1 / g : g)
        case .parametric(let c):
            let equation = TransferFunction.parametric(c)
            guard inverse else { return equation.decode(x) }
            // For types 3 and 4 the branches can be disjoint, or d can fall outside [0,1].
            // Limit the inverse of the linear branch to its actual domain (ICC Annex F.1).
            if c.type >= 3 {
                let p = c.parameters
                let d = p[4]
                let offset = c.type == 4 ? p[6] : 0
                if d > 1 || (d > 0 && x < equation.decode(d)) {
                    if p[3] == 0 { return min(1, d) }
                    return min(1, min(d, max(0, (x - offset) / p[3])))
                }
                if d <= 0 {
                    let upperOffset = c.type == 4 ? p[5] : 0
                    return min(1, max(0, (pow(max(0, x - upperOffset), 1 / p[0]) - p[2]) / p[1]))
                }
            }
            return min(1, max(0, equation.encode(x)))
        case .sampled(let table):
            let last = table.count - 1
            if inverse {
                // Annex F.1 uses the far end of an interior plateau and the near end of a terminal one.
                let sign = table[0] <= table[last] ? 1.0 : -1.0
                func ordinate(_ i: Int) -> Double { sign * Double(table[i]) }
                let target = min(ordinate(last), max(ordinate(0), x * 65535 * sign))
                let terminal = target == ordinate(last)
                var low = 0
                var high = last
                while high > low + 1 {
                    let mid = (low + high) / 2
                    if ordinate(mid) < target || (!terminal && ordinate(mid) == target) {
                        low = mid
                    } else {
                        high = mid
                    }
                }
                let span = ordinate(high) - ordinate(low)
                let f = span == 0 ? 0 : (target - ordinate(low)) / span
                return (Double(low) + f) / Double(last)
            }
            let p = x * Double(last)
            let lo = min(Int(p), last - 1)
            let a = Double(table[lo])
            return (a + (p - Double(lo)) * (Double(table[lo + 1]) - a)) / 65535
        }
    }
}
