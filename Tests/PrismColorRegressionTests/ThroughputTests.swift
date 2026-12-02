import Foundation
import PrismColorApple
import PrismColorCore
import Testing

/// Opt-in release measurement of packed conversion with reused tile buffers.
@Test(.enabled(if: ProcessInfo.processInfo.environment["PRISM_BATCH_BENCH"] == "1"))
func packedICCThroughput() throws {
    let tiled = ProcessInfo.processInfo.environment["PRISM_BATCH_TILES"] == "1"
    let pairs: [(RegressionProfile, RegressionProfile)] = [
        (.sRGB, .press16), (.press16, .sRGB), (.press16, .press8), (.genericCMYK, .sRGB), (.pressV4, .sRGB),
        (.sRGB, .proPhoto), (.sRGB, .grayGamma22),
    ]
    for (from, to) in pairs {
        let src = try from.load(), dst = try to.load()
        for bpc in [false, true] {
            let owned = try ColorConversion.make(
                from: src, to: dst,
                options: .init(
                    blackPoint: bpc ? .iso18619 : .off, policy: .prismV1))
            let legacy = try ColorConversion.make(
                from: src, to: dst, options: .init(blackPoint: bpc ? .colorSyncOption : .off))
            let oracle = try ICCConversion(
                from: src.profile, to: dst.profile, intent: .relativeColorimetric,
                policy: .prismV1, compensateBlack: bpc)
            func measure<T: FixedWidthInteger & UnsignedInteger>(_ type: T.Type) throws {
                let pixels = 1_000_000
                let tile = tiled ? 256 * 256 : pixels
                let ranges = stride(from: 0, to: pixels, by: tile).map { $0..<min(pixels, $0 + tile) }
                func bytes(_ range: Range<Int>, channels: Int) -> Range<Int> {
                    let stride = channels * MemoryLayout<T>.stride
                    return range.lowerBound * stride..<range.upperBound * stride
                }
                var state: UInt32 = 93
                let input = (0..<pixels * src.channelCount).map { _ -> T in
                    state = state &* 1_664_525 &+ 1_013_904_223
                    return T(state >> (32 - T.bitWidth))
                }
                var output = [T](repeating: 0, count: pixels * dst.channelCount)
                let precision: SampleLayout.Precision = T.bitWidth == 8 ? .uInt8 : .uInt16
                let layout = owned.inputLayout(precision: precision)
                func run(_ transform: ColorConversion) throws -> Double {
                    try input.withUnsafeBytes { a in
                        try output.withUnsafeMutableBytes { b in
                            let start = DispatchTime.now().uptimeNanoseconds
                            for range in ranges {
                                try transform.convert(.init(rebasing: a[bytes(range, channels: src.channelCount)]),
                                    layout: layout, into: .init(rebasing: b[bytes(range, channels: dst.channelCount)]),
                                    precision: precision)
                            }
                            return 1e9 / Double(DispatchTime.now().uptimeNanoseconds - start)
                        }
                    }
                }
                _ = try run(legacy)
                _ = try run(owned)
                var different = 0
                var maximum = 0
                for i in 0..<65536 {
                    var v = SIMD4<Double>.zero
                    for c in 0..<src.channelCount {
                        v[c] = Double(input[i * src.channelCount + c]) / Double(T.max)
                    }
                    let r = oracle.convert(v)
                    for c in 0..<dst.channelCount {
                        let expected = Int((min(1, max(0, r[c])) * Double(T.max)).rounded())
                        let error = abs(expected - Int(output[i * dst.channelCount + c]))
                        different += error == 0 ? 0 : 1
                        maximum = max(maximum, error)
                    }
                }
                #expect(maximum <= (T.bitWidth == 8 ? 0 : 1))
                var a = [Double]()
                var b = [Double]()
                for i in 0..<7 {
                    if !i.isMultiple(of: 2) {
                        b.append(try run(legacy))
                        a.append(try run(owned))
                    } else {
                        a.append(try run(owned))
                        b.append(try run(legacy))
                    }
                }
                // Also measure the allocating Float-output API.
                func floatRate(_ transform: ColorConversion) throws -> Double {
                    let start = DispatchTime.now().uptimeNanoseconds
                    let elements = try input.withUnsafeBytes { a in
                        try ranges.reduce(0) { total, range in
                            let tile = UnsafeRawBufferPointer(rebasing: a[bytes(range, channels: src.channelCount)])
                            return try total + transform.convert(tile, layout: layout).count
                        }
                    }
                    let nanos = DispatchTime.now().uptimeNanoseconds - start
                    #expect(elements == output.count)
                    return 1e9 / Double(nanos)
                }
                var ownedFloat = [Double]()
                var legacyFloat = [Double]()
                _ = try floatRate(owned)
                _ = try floatRate(legacy)
                for i in 0..<7 {
                    if !i.isMultiple(of: 2) {
                        legacyFloat.append(try floatRate(legacy))
                        ownedFloat.append(try floatRate(owned))
                    } else {
                        ownedFloat.append(try floatRate(owned))
                        legacyFloat.append(try floatRate(legacy))
                    }
                }
                print(
                    "RATE", from, "->", to, bpc, T.bitWidth, a.sorted()[3], b.sorted()[3],
                    "float", ownedFloat.sorted()[3], legacyFloat.sorted()[3], "diff", different, maximum)
            }
            try measure(UInt8.self)
            try measure(UInt16.self)
        }
    }
}
