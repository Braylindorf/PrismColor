@preconcurrency import ColorSync
import CryptoKit
import Foundation
import Metal
import PrismColorApple
import PrismColorCore
import PrismColorMetal
import Testing
import simd

@Test func hlgParametersMustFitMetal() throws {
    for inverse in [false, true] {
        for (peak, gamma) in [(1e-60, 1.2), (1e42, 1.2), (1000, inverse ? 1e-60 : 1e42)] {
            let stage = TransformStage.hlgDisplay(peak: peak, gamma: gamma, inverse: inverse)
            let plan = try TransformPlan(inputs: 3, stages: [stage])
            #expect(!UberKernel.supports(plan))
            #expect(throws: ColorError.self) { _ = try MetalProgram(plan) }
            #expect(throws: ColorError.self) {
                var emitter = MetalStageEmitter()
                _ = try emitter.emit(stage)
            }
        }
    }
}

/// Plans that exercise every stage form `MetalProgram` emits, plus real ICC display plans.
private func emitterCorpus() throws -> [(String, TransformPlan)] {
    var plans = [(String, TransformPlan)]()
    func add(_ name: String, _ inputs: Int, _ stages: [TransformStage]) throws {
        plans.append((name, try TransformPlan(inputs: inputs, stages: stages)))
    }
    let parametric = try [
        ParametricCurve(type: 0, parameters: [2.2]),
        ParametricCurve(type: 1, parameters: [2.4, 1.1, -0.1]),
        ParametricCurve(type: 2, parameters: [2.4, 1.1, -0.1, 0.02]),
        ParametricCurve(type: 3, parameters: [2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045]),
        ParametricCurve(type: 4, parameters: [2.2, 0.95, 0.05, 0.1, 0.03, 0.01, 0.002]),
        ParametricCurve(type: 3, parameters: [2.2, 1, 0, 0.5, 0]),
        ParametricCurve(type: 4, parameters: [2.2, 1, 0, 0.5, 1.5, 0.01, 0.02]),
        ParametricCurve(type: 3, parameters: [2.2, 1, 0, 0, 0.3]),
    ]
    try add("channels", 4, [.channels([2, 0, 1]), .channels([0, 1, 2, 0]), .channels([3])])
    try add("sampled", 3, [.sampled(channel: 1, samples: [0, 0.25, 0.75, 1]), .sampled(channel: 2, samples: [1, 0])])
    for (i, curve) in parametric.enumerated() {
        try add("parametric\(i)", 3, [
            .parametric(channel: 0, curve: curve, signedReflection: false),
            .parametric(channel: 2, curve: curve, signedReflection: true),
        ])
        try add("inverseParametric\(i)", 3, [.inverseCurve(channel: 1, curve: .parametric(curve))])
    }
    let transfers: [TransferFunction] = [
        .gamma(2.2), .sRGB, .parametric(parametric[3]), .bt709, .bt2020TwelveBit, .pq, .hlg, .vLog,
        .log(.sLog3), .log(.logC3(LogC3ExposureIndex(800)!)), .log(.logC4), .log(.acesCCT), .log(.davinciIntermediate),
        .log(.log3G10), .log(.canonLog2), .log(.canonLog3), .log(.blackmagicFilmGen5), .log(.fLog),
        .log(.fLog2), .log(.nLog), .log(.dLog),
    ]
    for (i, function) in transfers.enumerated() {
        try add("transfer\(i)", 3, [
            .transfer(channel: 0, function: function, encoding: false),
            .transfer(channel: 1, function: function, encoding: true),
        ])
    }
    try add("matrix", 3, [
        .matrix(SIMD4(1, 0.5, -0.25, 0.125), SIMD4(0, 1, 0, -1), SIMD4(0.333333, 0.1, 0.9, 1e-7)),
    ])
    try add("hlgDisplay", 3, [
        .hlgDisplay(peak: 1000, gamma: 1.2, inverse: false), .hlgDisplay(peak: 400, gamma: 1.03, inverse: true),
    ])
    try add("clamps", 4, [.clampNegative, .clampUnit(channel: 3)])
    try add("lab", 3, [.xyzToLab, .labToXYZ])
    try add("inverseCurves", 3, [
        .inverseCurve(channel: 0, curve: .identity), .inverseCurve(channel: 1, curve: .gamma(1.8)),
        .inverseCurve(channel: 2, curve: .sampled([0, 1000, 40000, 65535])),
        .inverseCurve(channel: 0, curve: .sampled([65535, 30000, 30000, 0])),
    ])
    try add("zeroInk3", 3, [.channels([0, 1, 2, 0]), .zeroInk(channels: 3)])
    try add("zeroInk1", 1, [.channels([0, 0, 0, 0]), .zeroInk(channels: 1)])
    try add("paperWhite", 4, [.channels([0, 1, 2]), .paperWhite])

    func table(_ grid: [Int], outputs: Int) throws -> LookupTable {
        let count = grid.reduce(outputs, *)
        var data = Data()
        for i in 0..<count { withUnsafeBytes(of: UInt16(truncatingIfNeeded: i &* 2654435761 >> 16)) { data += $0 } }
        return try LookupTable(grid: grid, outputs: outputs, data: data)
    }
    try add("inkVolume", 4, [.lookup(try table([5, 5, 5, 5], outputs: 3))])
    try add("lookup3D", 3, [.lookup(try table([3, 4, 5], outputs: 3))])
    try add("precise4D", 4, [.preciseLookup(try table([3, 3, 3, 3], outputs: 3))])
    try add("lookup1D", 1, [.lookup(try table([7], outputs: 4))])

    let p3 = try AppleProfile.colorSyncNamed(kColorSyncDisplayP3Profile.takeUnretainedValue())
    let sources: [(String, CFString)] = [
        ("genericCMYK", kColorSyncGenericCMYKProfile.takeUnretainedValue()),
        ("sRGB", kColorSyncSRGBProfile.takeUnretainedValue()),
        ("adobeRGB", kColorSyncAdobeRGB1998Profile.takeUnretainedValue()),
        ("genericGray", kColorSyncGenericGrayGamma22Profile.takeUnretainedValue()),
    ]
    for (name, profile) in sources {
        let source = try AppleProfile.colorSyncNamed(profile)
        for owned in [false, true] {
            let options = owned ? ConversionOptions(blackPoint: .iso18619, policy: .prismV1)
                : ConversionOptions(blackPoint: .colorSyncOption)
            let conversion = try ColorConversion.make(from: source, to: p3, options: options)
            if case .recognized(let plan) = conversion.inspectPlan(linearDisplayP3: true) {
                plans.append(("\(name)-\(owned ? "owned" : "linked")", plan))
            }
        }
    }
    return plans
}

@Test func standaloneStageLaneLimits() throws {
    var emitter = MetalStageEmitter()
    _ = try emitter.emit(.channels([3, 0]))
    _ = try emitter.emit(.sampled(channel: 3, samples: [0, 1]))
    #expect(throws: ColorError.self) { try emitter.emit(.channels([])) }
    for c in [-1, 4] {
        let curve = try ParametricCurve(type: 0, parameters: [2])
        let invalid: [TransformStage] = [
            .channels([c]), .clampUnit(channel: c), .transfer(channel: c, function: .sRGB, encoding: true),
            .parametric(channel: c, curve: curve, signedReflection: false), .sampled(channel: c, samples: [0, 1]),
            .inverseCurve(channel: c, curve: .sampled([0, 65535]))
        ]
        for stage in invalid {
            #expect(throws: ColorError.self) { try emitter.emit(stage) }
            #expect(emitter.coefficients == [0, 1])
        }
    }
}

@Test func standaloneSampledCurveLimits() throws {
    for n in [0, 1, 2, 65_536, 65_537] {
        let stages: [TransformStage] = [
            .sampled(channel: 0, samples: Array(repeating: 1, count: n)),
            .inverseCurve(channel: 0, curve: .sampled(Array(repeating: 1, count: n))),
        ]
        for stage in stages {
            var emitter = MetalStageEmitter()
            _ = try emitter.emit(.sampled(channel: 1, samples: [0, 1]))
            if n == 2 || n == 65_536 {
                _ = try emitter.emit(stage)
                #expect(emitter.coefficients.count == n + 2)
            } else {
                #expect(throws: ColorError.self) { try emitter.emit(stage) }
                #expect(emitter.coefficients == [0, 1])
            }
        }
    }
}

private func digest(_ text: String) -> String {
    SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined()
}

private func coefficientDigest(_ program: MetalProgram) -> String {
    let bytes = program.coefficients.withUnsafeBytes { Data($0) } + program.table.withUnsafeBytes { Data($0) }
    return SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
}

/// Generated source and host data for every corpus plan, recorded before the per-stage emitters were factored out.
@Test func emittedSourceIsUnchanged() throws {
    var lines = [String]()
    for (name, plan) in try emitterCorpus() {
        let program = try MetalProgram(plan)
        lines.append("\(name) \(digest(program.source)) \(coefficientDigest(program)) \(program.grid)")
    }
    let recorded = lines.joined(separator: "\n")
    if ProcessInfo.processInfo.environment["PRISM_RECORD_EMITTER"] != nil { print("EMITTER\n" + recorded + "\nEND") }
    #expect(recorded == emitterFixture)
}

private let emitterFixture = """
    channels f77819c7a9d2a3d6ef12b0a0150a0e8a300c2e3f3f7509b438e7f159f5687973 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    sampled 473fb2a890b87f78b1351b2fa5e4bf4898d25f1131a1dd9aac215485ee3b043f 80ba61088fff60fc7a9ac3a601448be6b9675cb1fbbe5fb88a160c77293a45b8 1
    parametric0 8f61aff754a7cd9d6b25f660a35b0e59a1090878dc296a85afb7d56a0de4c6d5 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    inverseParametric0 77e09489f574789f699b742629b06c7ef6082782bd63d1e251d36184a2f45623 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    parametric1 ee818d25545c0759c3844003032f8e61f084417713e0aeb7c8b9960975be5490 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    inverseParametric1 5839f204ff2a1adfca14bb287eb47f7d2ad213b346f8cf8a96c3bc3de74fc489 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    parametric2 3b8ac6e13b88491a531e8f39ee437e41bb8b99f9b2a2a918bf4e4a456b59d49b 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    inverseParametric2 fd9c4479cbf08a61cfd42f61a2c3e8729e000c9ed53df065f3dfd6d739093974 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    parametric3 39d6e0a86538af26d3fdc887fbea060bdbab597dec59e699be4e3e71998e1507 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    inverseParametric3 8cdf86a0e9f7078773d190564e9ed2175d36082173010e2add90ead611a0e781 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    parametric4 f81f578f2bea39b9522bdd7a9940018f78368bf460a69425141bd1297cd84aab 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    inverseParametric4 156ab889902ed575bd9ea7f0914065bf12cb21a23c6485fee212eff3f8fb1294 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    parametric5 c7182b67e98f4c346e1a6905d133eefd091cfe92f08507057f3e1970beb991ff 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    inverseParametric5 4352ca33dd41918a12cd22be286b24d35fb9d5a70a2e781259bde4e6c26251f8 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    parametric6 448ca689f124b2008881c11281324daa9905678126de9fecc370df420dd9504a 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    inverseParametric6 947957e4af77baa983824cb38484bad1eb69012e413b41101e74682344eb1a43 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    parametric7 a99eae51affe910cd3eb15e2994703e386f4fd5d7f47816e7f45a3777e3e4ecb 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    inverseParametric7 87cb737173612e05f299131b2e62d03a534187e364306d1acb6860b2a2e30d51 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer0 5c8ad2c3f70ca3f8172f3fb42b9101e545f62ff1d8b3685ca1abff75470f8c42 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer1 347e595f643f2eb1ec7525a224e9e65ade6c4edd15ec9aeeff3d9aaa3a0db324 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer2 1a405c340277aaf86230bb0e69a3511487292a74524f7ba306a17375a24ec89e 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer3 97cab028b69de263041767ab4a97edd092c984bc1862252da4230342470ae88b 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer4 4e9c9e26dd023690d5209fc130b78e0c8372d183cd949bfaea79c9bf0aadad82 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer5 7d0b4ce9ff8d9f401c31700485d12a4eef6bc30acdb37612cc77699ae095a24b 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer6 b70b7cc0c726f3ab24d1eb32b33d694343f64896668bc0e40bcf51bc23a9738e 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer7 8aba83933daffba4ab278acd42fb9b3204d26f93e0620088c9921e9fa50703d7 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer8 3902a27b1d71e1309d911510f87c45fba8edd05ae37d01d92f9c78bc9393d2bc 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer9 77a049989f3ade6e5fda0146663536fa43f3589554acf4b347e03894944d32a6 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer10 358fdc6b382095cee36a80be56da6882dd76bfb049ff9745ad5d151fa34965aa 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer11 33136e7998de980d34477ed7614220d6c6cf83c4a4787b3edd7dae432ea1e979 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer12 20df3fcff65cd687a4fd8083af8b5618a39b7011376f5cce014227e7413bdb89 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer13 840fc51a9da099e3c769ca7f2578e5431cbbee3769ecd944a4121a242f3bf783 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer14 c484bb02a657dd8603d284dcfc7d79b5e45a4c59825df1071078ed6a3291034d 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer15 0e0eafb52959ccb0f51e92c30563497937565bfd26eabf91bd112818cbcd69dd 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer16 b04ea21e4ab1570ab66cf7b176c630919fa1d13c330702a7c9be0578609557a5 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer17 0c1ae8cfba3ddc3dbcd977f75a2010ed4f46a107dd71cb9d8158c654778e9d6e 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer18 a0e55081c4303300ac1f08d60df3a5a9503a7586c269d6cc979d93512ead9232 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer19 6602c8dc9541e1182fa1da65c110f48e49e23b291cdfb30ddd53bdd51c8ae7ef 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    transfer20 bbeea256486e9fbebe85962e8b484d17822d5cb3c4008379c8bf0765dc29458a 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    matrix 7cb82064ead7ae98b0279b23df372f24879b2e2c97f102f5c67859ed20e28725 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    hlgDisplay 537739326f49ff6fa207fe4c909e74bd451414e9a4727f8cdef7925601621706 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    clamps 98f0e3414307bd59a86e3ccf5467c48c9078481be9f96d6bdb8c676e046de6d5 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    lab 63cd5917b16a9d831f75a4cf291d276b15abba26256df019f235e6df9f19d94a 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    inverseCurves f96d9e6ff0884e99b0a1ef9579cb500e118d4bf0c92ab5e6ad0205cfef3efa24 a9eb8441bf713a953c199449abeb3c4c0581f5cee053d8c6e279acec598cb172 1
    zeroInk3 bb1d6c81460a09cd51e436de970aa40883e3c7f2c07dcc67f2a5aa4132503754 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    zeroInk1 e5f38a95cde7ba6b4c1bb97f9780b43b7c721bb8f3c7bde3cf280de9dafe2895 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    paperWhite df0911f9022796cfadb52023ede1bdaca0dfe9c421f2ff39ed3885966e0f93df 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    inkVolume 95a17b79fbe1c9318de649d920cd76da27ee8d0e5f9f38de98beff961477f5e2 5ac18b31395dc50408cb0071cc5247131568d909111219b1724848c14c7bbe4e 5
    lookup3D 994d007afc0196feec0d7f9a969cd94db378c7c67f33cba636fc6c6320585315 9be54ad4430b11600d60da5221621b2e7ff28bd5a592a2a32c390cebe28ad8d9 1
    precise4D 3f369f04e8c2b605be4e057f65a3e600e310a54b167cc9edc1ed3ca74ceb6fb5 633be205201104c05c9dd2754266c6419ed4939eb72cdc58b4b6c8b665597a50 1
    lookup1D f1a7fd634fbe7ca6f892ee6cf970653019b7f45bc0e15d397672e3b203801a28 a3128af0d1096cfd4ab1b146f9cdbb894b49cd39d58a1314fb50459e9bb0d756 1
    genericCMYK-linked 573c4f339b14998adb4b82f9e27e12da66687fb431bc0c574d839eaea870747f bfda9fb6914970260c03f8cd9203714dff9d6f2812634987e5c9ae64b1bb8849 9
    genericCMYK-owned c80226eeb9d7c1b8b5f5413edf4b23af8ea0ed4cd16b2250ef3032d4aa368ec1 397fc802e5acb2c9de6bf87f40360cb9fc36b629c2e031346ccf320b4dec5d45 1
    sRGB-linked 164e23f7b6f589a64729eeb017c9a074f702a9c209ece0caebc51a4a6da4d35c 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    sRGB-owned 20fddd0db40a77bf58882c0fbea705122bb3763d35a7d9f908f5d8f652dd8d47 831d6dcceedc40fb65cf87be4d8ca6c378f4d2e9253282ca2941e3669bb51374 1
    adobeRGB-linked 3bcba93b62f5a2ca765fc8e91f0e36860243dd55d95d31d28fec65bc209395b6 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    adobeRGB-owned 62e1669ac078826589e8a669bb47d7ff00742fe54d3cadc716913e9d2bb52a0a 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    genericGray-linked e1730b1d653de2b471cda04709468cd0ca77e2c6c2e20c97a25166f218455ec4 15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b 1
    genericGray-owned 6a31a5aad4cf4e02c43a60cd8225fe4b6b70a9b5bb8d40cc12a149039fa6ca78 db56b7c2b63ebe5af96c9ce1f3bbc3631dc715ab0109ece4055bb57b4a4c66dd 1
    """

/// A kernel built from `helperSource` and `function(named:)` gives the same samples as the fused kernel.
@Test func embeddedFunctionMatchesFusedKernel() throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let queue = try #require(device.makeCommandQueue())
    for (name, plan) in try emitterCorpus() where ["transfer8", "matrix", "hlgDisplay", "inkVolume", "sRGB-owned"].contains(name) {
        let program = try MetalProgram(plan)
        let resources = try MetalResources(program, device: device)
        let embedded = "#include <metal_stdlib>\nusing namespace metal;\n" + MetalProgram.helperSource
            + program.function(named: "appColor") + """
            kernel void app(device const float4* input [[buffer(1)]], device float4* output [[buffer(2)]],
                            texture3d<float> table [[texture(2)]], device const float* curves [[buffer(0)]],
                            uint i [[thread_position_in_grid]]) { output[i] = appColor(input[i], table, curves); }
            """
        let library = try device.makeLibrary(source: embedded, options: nil)
        let app = try device.makeComputePipelineState(function: try #require(library.makeFunction(name: "app")))
        let input: [SIMD4<Float>] = (0..<256).map { (i: Int) -> SIMD4<Float> in
            let r: Float = Float(i % 7) / 6, g: Float = Float(i % 11) / 10
            let b: Float = Float(i % 13) / 12, a: Float = Float(i % 5) / 4
            return SIMD4(r, g, b, a)
        }
        var results = [[SIMD4<Float>]]()
        for pipeline in [resources.samples, app] {
            let buffer = try #require(device.makeBuffer(bytes: input, length: input.count * 16))
            let output = try #require(device.makeBuffer(length: input.count * 16))
            let command = try #require(queue.makeCommandBuffer())
            let encoder = try #require(command.makeComputeCommandEncoder())
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(buffer, offset: 0, index: 1)
            encoder.setBuffer(output, offset: 0, index: 2)
            resources.bindTables(to: encoder)
            encoder.dispatchThreads(.init(width: input.count, height: 1, depth: 1), threadsPerThreadgroup: .init(width: 64, height: 1, depth: 1))
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            results.append(Array(UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: SIMD4<Float>.self), count: input.count)))
        }
        #expect(results[0] == results[1], "\(name)")
    }
}
