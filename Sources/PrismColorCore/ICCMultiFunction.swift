import Foundation
import simd

/// ICC.1 §§10.12–13. Stages are retained in execution order in either direction.
struct ICCMultiFunction: Sendable {
    enum Stage: Sendable {
        case curves([ToneCurve])
        case matrix(simd_double3x3, XYZ)
        case clut(ICCGrid)

        func apply(_ sample: ICCSample) -> ICCSample {
            switch self {
            case .curves(let curves):
                var result = sample
                for (i, curve) in curves.enumerated() {
                    result[i] = min(1, max(0, curve.apply(sample[i], inverse: false)))
                }
                return result
            case .matrix(let matrix, let offset):
                return ICCSample(simd_clamp(matrix * sample.xyz + offset, .zero, .one), 0)
            case .clut(let grid): return grid.interpolate(sample, node: grid.node)
            }
        }
    }

    let inputs: Int
    let stages: [Stage]

    init(_ tag: ICCView, forward: Bool, inputs: Int, outputs: Int) throws {
        try tag.require(0, 32)
        guard tag.sig(0) == (forward ? "mAB " : "mBA "), tag.u32(4) == 0, tag.u16(10) == 0, (1...4).contains(inputs),
              (1...4).contains(outputs), tag.byte(8) == inputs, tag.byte(9) == outputs else {
            throw ColorError("ICC multi-function tag direction or channel counts disagree with the profile.", reason: .invalidICC)
        }
        self.inputs = inputs
        let b = tag.u32(12), matrix = tag.u32(16), m = tag.u32(20), clut = tag.u32(24), a = tag.u32(28)
        guard b != 0, (matrix == 0) == (m == 0), (clut == 0) == (a == 0),
              clut != 0 || inputs == outputs else { throw ColorError("Invalid ICC element combination.", reason: .invalidICC) }
        let offsets = [a, clut, m, matrix, b].filter { $0 != 0 }
        guard offsets.allSatisfy({ $0 >= 32 && $0 < tag.count && $0.isMultiple(of: 4) }),
              ![a,b,m].contains(where: { $0 != 0 && ($0 == matrix || $0 == clut) }),
              matrix == 0 || matrix != clut else { throw ColorError("Invalid ICC element offset.", reason: .invalidICC) }

        // Register individual curves so sets sharing complete curve records are legal.
        var ranges = [Range<Int>]()
        func record(_ start: Int, _ length: Int) throws {
            try tag.require(start, length)
            let range = start..<start + length
            guard !ranges.contains(where: { $0 != range && $0.overlaps(range) }) else {
                throw ColorError("Overlapping ICC elements.", reason: .invalidICC)
            }
            ranges.append(range)
        }
        func curveRanges(_ start: Int, _ count: Int) throws -> [Range<Int>] {
            if start == 0 { return [] }
            var pos = start
            var result = [Range<Int>]()
            for _ in 0..<count {
                try tag.require(pos, 12)
                guard tag.u32(pos + 4) == 0 else { throw ColorError("Invalid ICC curve header.", reason: .invalidICC) }
                let length: Int
                switch tag.sig(pos) {
                case "curv": length = 12 + 2 * tag.u32(pos + 8)
                case "para":
                    let counts = [1, 3, 4, 5, 7]
                    let type = tag.u16(pos + 8)
                    guard counts.indices.contains(type) else { throw ColorError("Unknown embedded ICC curve.", reason: .invalidICC) }
                    length = 12 + 4 * counts[type]
                default: throw ColorError("Invalid embedded ICC curve.", reason: .invalidICC)
                }
                guard length <= 2 * 1_048_576 + 12 else { throw ColorError("Embedded curve exceeds evaluator limit.", reason: .invalidICC) }
                try record(pos, length)
                result.append(pos..<pos + length)
                pos += (length + 3) & ~3
            }
            return result
        }
        let pcsWidth = forward ? outputs : inputs
        let aCurves = try curveRanges(a, forward ? inputs : outputs)
        let bCurves = try curveRanges(b, pcsWidth)
        let mCurves = try curveRanges(m, pcsWidth)
        var affine: Stage?
        if matrix != 0 {
            guard pcsWidth == 3 else { throw ColorError("ICC affine matrix requires three channels.", reason: .invalidICC) }
            try record(matrix, 48)
            func row(_ r: Int) -> XYZ {
                let p = matrix + r * 12
                return [tag.fixed(p), tag.fixed(p+4), tag.fixed(p+8)]
            }
            affine = .matrix(simd_double3x3(rows: [row(0), row(1), row(2)]), row(3))
        }
        var grid: Stage?
        if clut != 0 {
            let parsed = try ICCGrid(tag.slice(clut, tag.count - clut), inputs: inputs, outputs: outputs)
            try record(clut, parsed.length)
            grid = .clut(parsed)
        }
        var decoded = [Range<Int>: ToneCurve]()
        func curves(_ spans: [Range<Int>]) throws -> Stage? {
            if spans.isEmpty { return nil }
            return .curves(try spans.map { span in
                if let existing = decoded[span] { return existing }
                let curve = try tag.slice(span.lowerBound, span.count).curve()
                if case .gamma(let exponent) = curve, exponent == 0 { throw ColorError("Zero curve exponent.", reason: .invalidICC) }
                decoded[span] = curve
                return curve
            })
        }
        let sequence = try [curves(aCurves), grid, curves(mCurves), affine, curves(bCurves)].compactMap { $0 }
        stages = forward ? sequence : sequence.reversed()
    }

    func evaluate(_ x: ICCSample) -> ICCSample { stages.reduce(x) { $1.apply($0) } }
}

struct ICCGrid: Sendable {
    let dimensions: [Int]
    let outputs, nodes, length: Int
    private let width: Int
    private let data: ICCView
    private let last: ICCSample
    private let strides: SIMD4<Int>

    init(_ view: ICCView, inputs: Int, outputs: Int) throws {
        try view.require(0, 20)
        dimensions = (0..<inputs).map { view.byte($0) }
        width = view.byte(16)
        guard (inputs..<16).allSatisfy({ view.byte($0) == 0 }), (17..<20).allSatisfy({ view.byte($0) == 0 }),
              [1,2].contains(width), dimensions.allSatisfy({ $0 >= 2 }) else {
            throw ColorError("Invalid ICC CLUT grid or precision.", reason: .invalidICC)
        }
        self.outputs = outputs
        var bytes = width * outputs
        var axisStrides = SIMD4<Int>.zero
        var extents = ICCSample.one
        for i in dimensions.indices.reversed() {
            let n = dimensions[i]
            guard bytes <= (view.count - 20) / n else { throw ColorError("Truncated ICC CLUT.", reason: .invalidICC) }
            axisStrides[i] = bytes / (width * outputs)
            extents[i] = Double(n - 1)
            bytes *= n
        }
        nodes = bytes / (width * outputs)
        strides = axisStrides
        last = extents
        length = 20 + bytes
        data = view.slice(20, bytes)
    }

    func word(_ index: Int) -> UInt16 {
        UInt16(width == 2 ? data.u16(2 * index) : 257 * data.byte(index))
    }

    func node(_ i: Int) -> ICCSample {
        var v = ICCSample.zero
        for c in 0..<outputs { v[c] = Double(word(i * outputs + c)) / 65535 }
        return v
    }

    @inline(__always)
    func interpolate(_ sample: ICCSample, node: (Int) -> ICCSample) -> ICCSample {
        let p = simd_clamp(sample, .zero, .one) * last
        let lo = simd_min(p.rounded(.down), last - 1)
        let f = p - lo
        let origin = (SIMD4<Int>(lo) &* strides).wrappedSum()
        func mix(_ a: ICCSample, _ b: ICCSample, _ weight: Double) -> ICCSample { a + (b-a) * weight }
        func x(_ i: Int) -> ICCSample { mix(node(i), node(i + strides.x), f.x) }
        func xy(_ i: Int) -> ICCSample { mix(x(i), x(i + strides.y), f.y) }
        func xyz(_ i: Int) -> ICCSample { mix(xy(i), xy(i + strides.z), f.z) }
        switch dimensions.count {
        case 1: return x(origin)
        case 2: return xy(origin)
        case 3: return xyz(origin)
        default: return mix(xyz(origin), xyz(origin + strides.w), f.w)
        }
    }
}
