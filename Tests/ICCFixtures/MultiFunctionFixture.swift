import Foundation
import PrismColorCore

/// Independent v4 tag writer for evaluator, device and throughput tests.
public enum MultiFunctionFixture {
    public static func word(_ n: Int) -> Data {
        Data([24, 16, 8, 0].map { UInt8(truncatingIfNeeded: n >> $0) })
    }

    public static func tag(forward: Bool, inputs: Int, outputs: Int, grid: [Int],
                           affine: Bool, bytes: Int = 2) -> Data {
        var data = Data((forward ? "mAB " : "mBA ").utf8) + word(0)
        data += Data([UInt8(inputs), UInt8(outputs)]) + Data(repeating: 0, count: 22)
        func element(_ field: Int, _ payload: Data) {
            data[field..<field+4] = word(data.count)
            data += payload
            while !data.count.isMultiple(of: 4) { data.append(0) }
        }
        let identity = Data("curv".utf8) + word(0) + word(0)
        // B squares its input. Consecutive 14-byte curves require two bytes of padding.
        let square = Data("curv".utf8) + word(0) + word(1) + Data([2, 0, 0, 0])
        let pcs = forward ? outputs : inputs
        element(12, (0..<pcs).reduce(into: Data()) { d, _ in d += square })
        if affine {
            var matrix = Data()
            for i in 0..<9 { matrix += word(i.isMultiple(of: 4) ? 32768 : 0) }
            for _ in 0..<3 { matrix += word(16384) }
            element(16, matrix)
            element(20, (0..<pcs).reduce(into: Data()) { d, _ in d += identity })
        }
        if !grid.isEmpty {
            element(28, (0..<(forward ? inputs : outputs)).reduce(into: Data()) { d, _ in d += identity })
            var lut = Data(grid.map(UInt8.init)) + Data(repeating: 0, count: 16-grid.count)
            lut += Data([UInt8(bytes), 0, 0, 0])
            for i in 0..<grid.reduce(1, *) {
                var index = i
                var coordinate = [Double](repeating: 0, count: inputs)
                for c in grid.indices.reversed() {
                    coordinate[c] = Double(index % grid[c]) / Double(grid[c]-1)
                    index /= grid[c]
                }
                for c in 0..<outputs {
                    let x = 1 - coordinate[(c+1) % inputs]
                    let code = Int((x * (bytes == 1 ? 255 : 65535)).rounded())
                    if bytes == 2 { lut.append(UInt8(code >> 8)) }
                    lut.append(UInt8(truncatingIfNeeded: code))
                }
            }
            element(24, lut)
        }
        return data
    }

    /// A CMYK press profile with a pair of dimension-changing lutAToB and lutBToA tables.
    public static func press(grid: Int = 3) throws -> ICCProfile {
        let a = tag(forward: true, inputs: 4, outputs: 3, grid: Array(repeating: grid, count: 4), affine: true)
        let b = tag(forward: false, inputs: 3, outputs: 4, grid: Array(repeating: grid, count: 3), affine: true)
        var tables = [String: Data]()
        for i in 0..<3 { tables["A2B\(i)"] = a; tables["B2A\(i)"] = b }
        return try PressFixture.assemble(tables)
    }
}
