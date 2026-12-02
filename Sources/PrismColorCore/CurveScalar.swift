import Foundation

protocol CurveScalar {
    init(_ value: Double)
    static func + (lhs: Self, rhs: Self) -> Self
    static func - (lhs: Self, rhs: Self) -> Self
    static func * (lhs: Self, rhs: Self) -> Self
    static func / (lhs: Self, rhs: Self) -> Self
    static func power(_ x: Self, _ y: Self) -> Self
    static func maximum(_ x: Self, _ y: Self) -> Self
    static func magnitude(_ x: Self) -> Self
    static func signed(_ x: Self, _ y: Self) -> Self
    static func naturalLog(_ x: Self) -> Self
    static func exponential(_ x: Self) -> Self
    static func logTen(_ x: Self) -> Self
    static func logTwo(_ x: Self) -> Self
    static func expTwo(_ x: Self) -> Self
    static func clamp(_ x: Self, _ low: Self, _ high: Self) -> Self
    static func below(_ x: Self, _ cut: Self, _ low: () -> Self, _ high: () -> Self) -> Self
}

extension Double: CurveScalar {
    static func power(_ x: Self, _ y: Self) -> Self { pow(x, y) }
    static func maximum(_ x: Self, _ y: Self) -> Self { max(x, y) }
    static func magnitude(_ x: Self) -> Self { abs(x) }
    static func signed(_ x: Self, _ y: Self) -> Self { copysign(x, y) }
    static func naturalLog(_ x: Self) -> Self { log(x) }
    static func exponential(_ x: Self) -> Self { exp(x) }
    static func logTen(_ x: Self) -> Self { log10(x) }
    static func logTwo(_ x: Self) -> Self { log2(x) }
    static func expTwo(_ x: Self) -> Self { exp2(x) }
    static func clamp(_ x: Self, _ low: Self, _ high: Self) -> Self { min(max(x, low), high) }
    static func below(_ x: Self, _ cut: Self, _ low: () -> Self, _ high: () -> Self) -> Self {
        x < cut ? low() : high()
    }
}

extension Float: CurveScalar {
    static func power(_ x: Self, _ y: Self) -> Self { pow(x, y) }
    static func maximum(_ x: Self, _ y: Self) -> Self { max(x, y) }
    static func magnitude(_ x: Self) -> Self { abs(x) }
    static func signed(_ x: Self, _ y: Self) -> Self { copysign(x, y) }
    static func naturalLog(_ x: Self) -> Self { log(x) }
    static func exponential(_ x: Self) -> Self { exp(x) }
    static func logTen(_ x: Self) -> Self { log10(x) }
    static func logTwo(_ x: Self) -> Self { log2(x) }
    static func expTwo(_ x: Self) -> Self { exp2(x) }
    static func clamp(_ x: Self, _ low: Self, _ high: Self) -> Self { min(max(x, low), high) }
    static func below(_ x: Self, _ cut: Self, _ low: () -> Self, _ high: () -> Self) -> Self {
        x < cut ? low() : high()
    }
}

struct ShaderScalar: CurveScalar {
    let source: String
    init(_ source: String) { self.source = source }
    init(_ value: Double) { source = String(Float(value)) + "f" }
    static func + (lhs: Self, rhs: Self) -> Self { Self("(\(lhs.source) + \(rhs.source))") }
    static func - (lhs: Self, rhs: Self) -> Self { Self("(\(lhs.source) - \(rhs.source))") }
    static func * (lhs: Self, rhs: Self) -> Self { Self("(\(lhs.source) * \(rhs.source))") }
    static func / (lhs: Self, rhs: Self) -> Self { Self("(\(lhs.source) / \(rhs.source))") }
    static func power(_ x: Self, _ y: Self) -> Self { Self("pow(\(x.source), \(y.source))") }
    static func maximum(_ x: Self, _ y: Self) -> Self { Self("max(\(x.source), \(y.source))") }
    static func magnitude(_ x: Self) -> Self { Self("abs(\(x.source))") }
    static func signed(_ x: Self, _ y: Self) -> Self { Self("copysign(\(x.source), \(y.source))") }
    static func naturalLog(_ x: Self) -> Self { Self("log(\(x.source))") }
    static func exponential(_ x: Self) -> Self { Self("exp(\(x.source))") }
    static func logTen(_ x: Self) -> Self { Self("log10(\(x.source))") }
    static func logTwo(_ x: Self) -> Self { Self("log2(\(x.source))") }
    static func expTwo(_ x: Self) -> Self { Self("exp2(\(x.source))") }
    static func clamp(_ x: Self, _ low: Self, _ high: Self) -> Self {
        Self("clamp(\(x.source), \(low.source), \(high.source))")
    }
    static func below(_ x: Self, _ cut: Self, _ low: () -> Self, _ high: () -> Self) -> Self {
        Self("(\(x.source) < \(cut.source) ? \(low().source) : \(high().source))")
    }
}
