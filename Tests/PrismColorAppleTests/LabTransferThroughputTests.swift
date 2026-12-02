@preconcurrency import ColorSync
import CoreGraphics
import Foundation
import PrismColorApple
import PrismColorCore
import Testing

@Test(.enabled(if: ProcessInfo.processInfo.environment["PRISM_LAB_TRANSFER_BENCH"] == "1"))
func packedLabTransferThroughput() throws {
    #if DEBUG
    Issue.record("Measure packed throughput in a release build.")
    #else
    let count = 512 * 512
    let clock = ContinuousClock()
    var checksum = 0.0
    func pair<A: BenchmarkSample, B: BenchmarkSample>(
        _ label: String, _ baseline: () throws -> [A], _ candidate: () throws -> [B]
    ) throws {
        func time<T: BenchmarkSample>(_ convert: () throws -> [T]) throws -> Double {
            let start = clock.now
            let result = try convert()
            let elapsed = start.duration(to: clock.now).components
            checksum += result[result.count / 2].asDouble
            return Double(count) / (Double(elapsed.seconds) + Double(elapsed.attoseconds) / 1e18) / 1e6
        }
        _ = try time(baseline)
        _ = try time(candidate)
        var a = [Double]()
        var b = [Double]()
        for i in 0..<7 {
            if i.isMultiple(of: 2) {
                a.append(try time(baseline))
                b.append(try time(candidate))
            } else {
                b.append(try time(candidate))
                a.append(try time(baseline))
            }
        }
        print("THROUGHPUT", label, "baseline", a.sorted()[3], "candidate", b.sorted()[3], "MP/s")
    }

    var seed: UInt32 = 703
    func codes(_ channels: Int) -> [UInt16] {
        (0..<(count * channels)).map { _ in
            seed = seed &* 1_664_525 &+ 1_013_904_223
            return UInt16(seed >> 16)
        }
    }

    let tone = try GrayEncoding(white: .d65, transfer: .sRGB)
    let linearTone = try GrayEncoding(white: .d65, transfer: .gamma(1))
    func encoding(_ tone: GrayEncoding) throws -> RGBEncoding {
        try RGBEncoding(red: .init(0.64, 0.33), green: .init(0.30, 0.60), blue: .init(0.15, 0.06), tone: tone)
    }
    let rgb = try AppleProfile(ICCWriter.rgb(encoding(tone), description: "Bench RGB", copyright: ""))
    let linearRGB = try AppleProfile(ICCWriter.rgb(encoding(linearTone), description: "Bench linear RGB", copyright: ""))
    let gray = try AppleProfile(ICCWriter.gray(white: .d65, curve: .gamma(1.8), description: "Bench gray", copyright: ""))
    let linearGray = try AppleProfile(ICCWriter.gray(linearTone, description: "Bench linear gray", copyright: ""))
    let press = try AppleProfile.colorSyncNamed(kColorSyncGenericCMYKProfile.takeUnretainedValue())
    let lab = try AppleProfile.colorSyncNamed(kColorSyncGenericLabProfile.takeUnretainedValue())
    let options = ConversionOptions(policy: .specification)
    let labEncoding = LabEncoding.tiffICCLab
    for profile in [rgb, gray, press] {
        let input16 = codes(profile.channelCount)
        let input8 = input16.map { UInt8($0 >> 8) }
        let inputFloat = input16.map { Float($0) / 65535 }
        let name = profile.colorModel.displayName
        let toLab = try LabConversion(profile: profile, direction: .deviceToLab, options: options)
        let fromLab = try LabConversion(profile: profile, direction: .labToDevice, options: options)
        let platformToLab = try ColorConversion.make(from: profile, to: lab)
        let platformFromLab = try ColorConversion.make(from: lab, to: profile)
        let lab8 = try toLab.convert8(input8, encoding: labEncoding)
        let lab16 = try toLab.convert16(input16, encoding: labEncoding)
        let labFloat = try toLab.convert(inputFloat)
        var nativeLab = labFloat
        for i in stride(from: 0, to: labFloat.count, by: 3) {
            nativeLab[i] = labFloat[i] / 100
            nativeLab[i + 1] = labFloat[i + 1] / 256 + 0.5
            nativeLab[i + 2] = labFloat[i + 2] / 256 + 0.5
        }
        // Use the same output byte depth on each side. The platform baseline uses its
        // native normalized Lab coding and the candidate includes ICCLab file coding.
        try pair("Lab out \(name) 8", { try platformToLab.convert8(input8) },
                 { try toLab.convert8(input8, encoding: labEncoding) })
        try pair("Lab out \(name) 16", { try platformToLab.convert16(input16) },
                 { try toLab.convert16(input16, encoding: labEncoding) })
        try pair("Lab out \(name) Float32", { try platformToLab.convert(inputFloat) }, { try toLab.convert(inputFloat) })
        let native8 = nativeLab.map { UInt8((min(1, max(0, $0)) * 255).rounded()) }
        let native16 = nativeLab.map { UInt16((min(1, max(0, $0)) * 65535).rounded()) }
        try pair("Lab in \(name) 8", { try platformFromLab.convert8(native8) },
                 { try fromLab.convert8(lab8, encoding: labEncoding) })
        try pair("Lab in \(name) 16", { try platformFromLab.convert16(native16) },
                 { try fromLab.convert16(lab16, encoding: labEncoding) })
        try pair("Lab in \(name) Float32", { try platformFromLab.convert(nativeLab) }, { try fromLab.convert(labFloat) })
    }

    for (profile, linear) in [(rgb, linearRGB), (gray, linearGray)] {
        let input16 = codes(profile.channelCount)
        let input8 = input16.map { UInt8($0 >> 8) }
        let inputFloat = input16.map { Float($0) / 65535 }
        let transfer = try ProfileTransferCurves.resolve(profile.profile).get()
        let decode = try ColorConversion.make(from: profile, to: linear, options: options)
        let encode = try ColorConversion.make(from: linear, to: profile, options: options)
        let name = profile.colorModel.displayName
        try pair("TRC round trip \(name) 8",
                 { try encode.convert(decode.convert(input8)).map { UInt8((min(1, max(0, $0)) * 255).rounded()) } },
                 { try transfer.encode8(transfer.decode(input8)) })
        try pair("TRC round trip \(name) 16",
                 { try encode.convert(decode.convert(input16)).map { UInt16((min(1, max(0, $0)) * 65535).rounded()) } },
                 { try transfer.encode16(transfer.decode(input16)) })
        try pair("TRC round trip \(name) Float32",
                 { try encode.convert(decode.convert(inputFloat)) },
                 { try transfer.encode(transfer.decode(inputFloat)) })
    }
    print("THROUGHPUT checksum", checksum)
    #endif
}

private protocol BenchmarkSample { var asDouble: Double { get } }
extension UInt8: BenchmarkSample { fileprivate var asDouble: Double { Double(self) } }
extension UInt16: BenchmarkSample { fileprivate var asDouble: Double { Double(self) } }
extension Float: BenchmarkSample { fileprivate var asDouble: Double { Double(self) } }
