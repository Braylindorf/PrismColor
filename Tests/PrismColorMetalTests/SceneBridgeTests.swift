@preconcurrency import ColorSync
import Metal
import PrismColorApple
import PrismColorCore
import PrismColorMetal
import Testing
import simd

@Suite struct SceneBridgeTests {
    private struct Target {
        let name: String
        let encoding: RGBEncoding

        init(
            _ name: String, _ red: Chromaticity, _ green: Chromaticity, _ blue: Chromaticity,
            white: Chromaticity = .d65, adaptation: ChromaticAdaptation = .bradford
        ) throws {
            self.name = name
            encoding = try RGBEncoding(red: red, green: green, blue: blue,
                                       tone: GrayEncoding(white: white, transfer: .gamma(1), reference: .scene),
                                       adaptation: adaptation)
        }
    }

    // Primaries and whites mirror PrismColorCatalog/SceneWorkingSpaces.swift and WorkingSpaces.swift.
    private static func targets() throws -> [Target] {
        try [
            // ITU-T H.273 Table 2, values 1 and 9 (BT.709 and BT.2020).
            Target("709", .init(0.64, 0.33), .init(0.30, 0.60), .init(0.15, 0.06)),
            Target("2020", .init(0.708, 0.292), .init(0.170, 0.797), .init(0.131, 0.046)),
            // Academy ACEScg specification, Color space primaries and White point tables.
            Target("ACEScg", .init(0.713, 0.293), .init(0.165, 0.830), .init(0.128, 0.044),
                   white: .acesWhite, adaptation: .cat02),
            // Blackmagic Design DaVinci Wide Gamut Intermediate, DaVinci WG Primaries and White Point.
            Target("DWG", .init(0.8000, 0.3130), .init(0.1682, 0.9877), .init(0.0790, -0.1155)),
            // ARRI LogC4 Specification, sections 4.2.1 and 4.2.2.
            Target("AWG4", .init(0.7347, 0.2653), .init(0.1424, 0.8576), .init(0.0991, -0.0308), adaptation: .cat02),
        ]
    }

    private enum Source: String {
        case sRGB, adobeRGB, romm, cmyk, displayP3, gray, grayGamma22

        static let linkedFixtures: [Self] = [.sRGB, .adobeRGB, .romm, .cmyk, .displayP3]
        static let ownedFixtures: [Self] = [.sRGB, .adobeRGB, .romm, .cmyk, .gray, .grayGamma22]

        // ColorSyncProfile.h names the system profiles, including ROMM RGB (ProPhoto).
        func load() throws -> AppleProfile {
            let name = switch self {
            case .sRGB: kColorSyncSRGBProfile
            case .adobeRGB: kColorSyncAdobeRGB1998Profile
            case .romm: kColorSyncROMMRGBProfile
            case .cmyk: kColorSyncGenericCMYKProfile
            case .displayP3: kColorSyncDisplayP3Profile
            case .gray: kColorSyncGenericGrayProfile
            case .grayGamma22: kColorSyncGenericGrayGamma22Profile
            }
            let systemName = try #require(name)
            return try AppleProfile.colorSyncNamed(systemName.takeUnretainedValue())
        }
    }

    private static func loadIfAvailable(_ kind: Source) throws -> AppleProfile? {
        do {
            return try kind.load()
        } catch let error as ColorError where error.reason == .missingSystemProfile {
            print("Skipping \(kind.rawValue). \(error.message)")
            return nil
        }
    }

    private static func displayP3() throws -> AppleProfile {
        try AppleProfile.colorSyncNamed(kColorSyncDisplayP3Profile.takeUnretainedValue())
    }

    private static func linearP3() throws -> RGBEncoding {
        // Apple Display P3 Color Encoding, ICC registry, RGB primaries and White point chromaticity.
        try Target("P3", .init(0.68, 0.32), .init(0.265, 0.690), .init(0.15, 0.06)).encoding
    }

    private static func patches(channels: Int) -> [SIMD4<Float>] {
        // Normalized device endpoints and seven intermediate levels, as in the architecture's 9^3 comparison.
        var patches = [SIMD4<Float>.zero]
        for c in 0..<channels {
            patches = patches.flatMap { prefix in (0...8).map { level in
                var sample = prefix
                sample[c] = Float(level) / 8
                return sample
            } }
        }
        // Same deterministic generator and initial state as DisplayTests, 24-bit normalized fractions.
        var state: UInt32 = 83
        for _ in 0..<1024 {
            var sample = SIMD4<Float>.zero
            for c in 0..<channels {
                state = state &* 1_664_525 &+ 1_013_904_223
                sample[c] = Float(state >> 8) / 16_777_215
            }
            patches.append(sample)
        }
        return patches
    }

    // Error is relative above 1/16 of diffuse white and absolute below that floor. The score
    // divides the absolute branch by the floor so one threshold expresses both budgets.
    private struct Errors {
        private static let floor = 1.0 / 16
        private var scores: [Double] = []
        private(set) var absoluteBelowFloor = 0.0
        private(set) var relativeAboveFloor = 0.0

        mutating func add(_ actual: SIMD3<Double>, reference: SIMD3<Double>) {
            for c in 0..<3 {
                let magnitude = abs(reference[c])
                let difference = abs(actual[c] - reference[c])
                guard difference.isFinite else {
                    scores.append(.infinity)
                    continue
                }
                if magnitude < Self.floor {
                    absoluteBelowFloor = max(absoluteBelowFloor, difference)
                } else {
                    relativeAboveFloor = max(relativeAboveFloor, difference / magnitude)
                }
                scores.append(difference / max(magnitude, Self.floor))
            }
        }

        func summary() -> (max: Double, p99: Double) {
            let sorted = scores.sorted()
            guard let maximum = sorted.last else { return (.infinity, .infinity) }
            return (maximum, sorted[sorted.count * 99 / 100])
        }
    }

    @Test(arguments: [BlackPointMode.off, .colorSyncOption])
    func linkedIntentQualification(blackPoint: BlackPointMode) throws {
        let p3 = try Self.displayP3()
        let linearP3 = try Self.linearP3()
        let targets = try Self.targets().map { target in
            let t = target.encoding
            // ICCWriter uses Bradford-adapted D50 colorants (ICC.1 Annex E.3). Qualify the
            // composition with that CAT at both ends. declaredAdaptation() checks the CAT02
            // and CAT16 paths against the analytic reference with their actual white adaptation.
            let bradford = try RGBEncoding(red: t.red, green: t.green, blue: t.blue, tone: t.tone)
            let profile = try AppleProfile(
                ICCWriter.rgb(bradford, description: "Prism Linear " + target.name, copyright: ""))
            return (target.name, bradford, profile)
        }
        let enabled = SceneBridge.enabledIntents(behavior: .v1)
        var qualified: Set<RenderingIntent> = []
        for intent in RenderingIntent.allCases {
            var passesEveryPair = true
            let options = ConversionOptions(intent: intent, blackPoint: blackPoint)
            for kind in Source.linkedFixtures {
                let source = try kind.load()
                let inputs = Self.patches(channels: source.channelCount)
                let packed = inputs.flatMap { sample in (0..<source.channelCount).map { sample[$0] } }
                let p3Leg = try ColorConversion.make(from: source, to: p3, options: options)
                for (name, encoding, profile) in targets {
                    let bridge = try SceneBridge(from: source, to: encoding, options: options, behavior: .v1)
                    let analytic = try EncodingConversion(from: linearP3, to: encoding)
                    let linked = try ColorConversion.make(from: source, to: profile, options: options)
                    let direct = try linked.convert(packed)
                    var errors = Errors()
                    for (i, input) in inputs.enumerated() {
                        let sample = SIMD4<Double>(input)
                        // Measure the unqualified absolute-intent composition without exposing it to callers.
                        let actual = try enabled.contains(intent)
                            ? bridge.convert(sample) : analytic.convert(p3Leg.linearDisplayP3(sample))
                        let reference = SIMD3(Double(direct[3 * i]), Double(direct[3 * i + 1]), Double(direct[3 * i + 2]))
                        errors.add(actual, reference: reference)
                    }
                    let stats = errors.summary()
                    // 8e-4 relative above 1/16 and 5e-5 absolute below it. ICC.1 §§4.6 and 4.14
                    // encode each XYZ coefficient with a 2^-16 step. Matrix inversion and signed
                    // channel cancellation amplify that rounding, alongside the CMM's Float rounding.
                    let passes = stats.max <= 8e-4
                    let expected = intent != .absoluteColorimetric || (kind != .romm && name != "ACEScg")
                    let label = "\(blackPoint) \(intent) \(kind.rawValue) \(name)"
                    print("ColorSync", label, stats.max, stats.p99, errors.absoluteBelowFloor,
                          errors.relativeAboveFloor, passes ? "pass" : "fail", enabled.contains(intent))
                    #expect(passes == expected, "\(label) score \(stats.max)")
                    passesEveryPair = passesEveryPair && passes
                    if enabled.contains(intent) {
                        _ = try #require(bridge.inspectPlan().plan)
                    } else {
                        Self.expectUnsupported(bridge, mentioning: String(describing: intent))
                    }
                }
            }
            if passesEveryPair { qualified.insert(intent) }
        }
        #expect(enabled == qualified)
        #expect(enabled == [.perceptual, .relativeColorimetric, .saturation])
    }

    @Test func declaredAdaptation() throws {
        let source = try Source.sRGB.load()
        let p3 = try Self.linearP3()
        let leg = try ColorConversion.make(from: source, to: Self.displayP3())
        let legPlan = try #require(leg.inspectPlan(linearDisplayP3: true).plan)
        let aces = try #require(Self.targets().first { $0.name == "ACEScg" }).encoding
        let cat16 = try Target("ACEScg CAT16", aces.red, aces.green, aces.blue, white: .acesWhite, adaptation: .cat16)
        for target in try Self.targets() + [cat16] {
            let bridge = try SceneBridge(from: source, to: target.encoding)
            let plan = try #require(bridge.inspectPlan().plan)
            #expect(plan.inputs == legPlan.inputs && plan.outputs == 3)
            #expect(plan.stages.count == legPlan.stages.count + 1)
            let prefix = try TransformPlan(inputs: plan.inputs, stages: Array(plan.stages.dropLast()))
            let original = try MetalProgram(legPlan)
            let preserved = try MetalProgram(prefix)
            #expect(preserved.source == original.source && preserved.coefficients == original.coefficients
                    && preserved.table == original.table)
            let stage = try #require(plan.stages.last)
            guard case .matrix(let r, let g, let b) = stage else {
                Issue.record("Expected a single working-space matrix at the end of the plan.")
                continue
            }
            #expect(r.w == 0 && g.w == 0 && b.w == 0)
            let matrixOnly = try TransformPlan(inputs: 3, stages: [stage])
            let analytic = try EncodingConversion(from: p3, to: target.encoding)
            let white = try matrixOnly.referenceEvaluate([1, 1, 1, 0])
            let whiteRGB = SIMD3(white.x, white.y, white.z)
            #expect(simd_abs(whiteRGB - .one).max() <= 1e-7)
            // Compare the Float matrix with the Double analytic conversion, including cancellation
            // near zero. 1e-6 relative above 1/16 and 6.25e-8 absolute below it cover coefficient rounding.
            var matrixErrors = Errors()
            var referenceErrors = Errors()
            for input in Self.patches(channels: 3) {
                let sample = SIMD4<Double>(input)
                let rgb = SIMD3(sample.x, sample.y, sample.z)
                let result = try matrixOnly.referenceEvaluate(sample)
                matrixErrors.add(SIMD3(result.x, result.y, result.z), reference: analytic.convert(rgb))
                let reference = analytic.convert(try leg.linearDisplayP3(sample))
                referenceErrors.add(try bridge.convert(sample), reference: reference)
            }
            print("CAT", target.name, matrixErrors.summary().max, matrixErrors.absoluteBelowFloor,
                  matrixErrors.relativeAboveFloor, referenceErrors.summary().max, simd_abs(whiteRGB - .one).max())
            #expect(matrixErrors.summary().max <= 1e-6)
            #expect(referenceErrors.summary().max == 0)
        }
    }

    @Test(arguments: [BlackPointMode.off, .colorSyncOption])
    func cpuAgreesWithMetal(blackPoint: BlackPointMode) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let targets = try Self.targets()
        let intents = RenderingIntent.allCases.filter { SceneBridge.enabledIntents().contains($0) }
        for kind in Source.linkedFixtures {
            let source = try kind.load()
            let inputs = Self.patches(channels: source.channelCount)
            for intent in intents {
                for target in targets {
                    let options = ConversionOptions(intent: intent, blackPoint: blackPoint)
                    let bridge = try SceneBridge(from: source, to: target.encoding, options: options)
                    #expect(bridge.inputChannels == source.channelCount)
                    #expect(bridge.behavior == .v1)
                    let plan = try #require(bridge.inspectPlan().plan)
                    let program = try MetalProgram(plan)
                    let resources = try MetalResources(program, device: device, options: VideoUniforms.compileOptions())
                    let actual = try Self.evaluate(inputs, resources: resources, device: device, queue: queue)
                    var errors = Errors()
                    for (input, output) in zip(inputs, actual) {
                        let expected = try bridge.convert(SIMD4<Double>(input))
                        errors.add(SIMD3(Double(output.x), Double(output.y), Double(output.z)), reference: expected)
                    }
                    let stats = errors.summary()
                    let label = "\(blackPoint) \(intent) \(kind.rawValue) \(target.name)"
                    print("Metal", label, stats.max, stats.p99, errors.absoluteBelowFloor, errors.relativeAboveFloor)
                    // Above 1/16 use 3e-6 relative for RGB and 0.003 for CMYK. Below it use 1.875e-7
                    // and 0.0001875 absolute. RGB uses Float shapers and two matrices. CMYK also adds
                    // the hardware-filtered RGBA16Unorm CLUT and its interpolation precision.
                    #expect(stats.max <= (kind == .cmyk ? 0.003 : 3e-6), "\(label) score \(stats.max)")
                    if kind == .romm && target.name == "709" {
                        // ROMM's normalized green primary falls outside P3 and Rec.709.
                        let green = try #require(inputs.firstIndex(of: [0, 1, 0, 0]))
                        let cpu = try bridge.convert(SIMD4<Double>(inputs[green]))
                        #expect(cpu.x < 0 && cpu.y > 1 && cpu.z < 0)
                        #expect(actual[green].x < 0 && actual[green].y > 1 && actual[green].z < 0)
                    }
                }
            }
        }
    }

    @Test(arguments: [BlackPointMode.off, .iso18619])
    func ownedIntentQualification(blackPoint: BlackPointMode) throws {
        let qualified = SceneBridge.enabledIntents(policy: .prismV1)
        #expect(qualified == [.perceptual, .relativeColorimetric, .saturation])
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let p3 = try Self.displayP3()
        let linearP3 = try Self.linearP3()
        let targets = try Self.targets()
        for kind in Source.ownedFixtures {
            guard let source = try Self.loadIfAvailable(kind) else { continue }
            let inputs = Self.patches(channels: source.channelCount)
            for intent in RenderingIntent.allCases where qualified.contains(intent) {
                let options = ConversionOptions(intent: intent, blackPoint: blackPoint, policy: .prismV1)
                let display = try ColorConversion.make(from: source, to: p3, options: options)
                #expect(display.route == .owned(.prismV1))
                let displayProgram = try MetalProgram(#require(display.inspectPlan(linearDisplayP3: true).plan))
                let displayRGB = try inputs.map { try display.linearDisplayP3(SIMD4<Double>($0)) }
                for target in targets {
                    let bridge = try SceneBridge(from: source, to: target.encoding, options: options)
                    let analytic = try EncodingConversion(from: linearP3, to: target.encoding)
                    let plan = try #require(bridge.inspectPlan().plan)
                    #expect(plan.inputs == source.channelCount && plan.outputs == 3)
                    let prefix = try MetalProgram(TransformPlan(inputs: plan.inputs, stages: Array(plan.stages.dropLast())))
                    #expect(prefix.source == displayProgram.source && prefix.coefficients == displayProgram.coefficients
                            && prefix.table == displayProgram.table)
                    let resources = try MetalResources(MetalProgram(plan), device: device,
                                                       options: VideoUniforms.compileOptions())
                    let gpu = try Self.evaluate(inputs, resources: resources, device: device, queue: queue)
                    var metalErrors = Errors()
                    var displayErrors = Errors()
                    for i in inputs.indices {
                        let cpu = try bridge.convert(SIMD4<Double>(inputs[i]))
                        displayErrors.add(cpu, reference: analytic.convert(displayRGB[i]))
                        metalErrors.add(SIMD3(Double(gpu[i].x), Double(gpu[i].y), Double(gpu[i].z)), reference: cpu)
                    }
                    let label = "\(blackPoint) \(intent) \(kind.rawValue) \(target.name)"
                    print("OwnedBridge", label, metalErrors.summary().max, metalErrors.absoluteBelowFloor,
                          metalErrors.relativeAboveFloor, displayErrors.summary().max)
                    #expect(displayErrors.summary().max == 0, "\(label) CPU differs from owned display")
                    #expect(metalErrors.summary().max <= (kind == .cmyk ? 3e-3 : 3e-6), "\(label) Metal budget")
                }
            }
        }
    }

    @Test func frozenOwnedBridgeV1() throws {
        typealias Fixture = (source: Source, target: String, off: SIMD3<Double>, iso: SIMD3<Double>?)
        let fixtures: [Fixture] = [
            (.sRGB, "709", [0.5225699622797357, 0.05085648490031312, 0.21410149895008254], nil),
            (.adobeRGB, "2020", [0.479521445557294, 0.09616971529672876, 0.21761454558678608], nil),
            (.romm, "709", [-0.7275360613047522, 1.2317416889028883, -0.15329950008405438], nil),
            (.cmyk, "ACEScg", [0.11006840027410715, 0.2042499649018137, 0.17516295907093107],
                             [0.10656278801385882, 0.20111545019408017, 0.17191379842215565]),
            (.gray, "DWG", [0.2870194646910973, 0.2870135925252416, 0.2870170766090648], nil),
            (.grayGamma22, "AWG4", [0.21404612150669905, 0.21404157499635598, 0.21404457316080097], nil),
        ]
        let targets = try Self.targets()
        for (kind, name, off, iso) in fixtures {
            guard let source = try Self.loadIfAvailable(kind) else { continue }
            let target = try #require(targets.first { $0.name == name }).encoding
            let sample: SIMD4<Double> = switch kind {
            case .cmyk: [0.75, 0.25, 0.5, 0.125]
            case .romm: [0, 1, 0, 0]
            case .gray, .grayGamma22: [0.5, 7, 8, 9]
            default: [0.75, 0.25, 0.5, 0]
            }
            for (blackPoint, expected) in [(BlackPointMode.off, off), (.iso18619, iso ?? off)] {
                let options = ConversionOptions(blackPoint: blackPoint, policy: .prismV1)
                let bridge = try SceneBridge(from: source, to: target, options: options)
                var errors = Errors()
                errors.add(try bridge.convert(sample), reference: expected)
                #expect(errors.summary().max <= 2e-12, "\(blackPoint) \(kind.rawValue) \(name)")
                if kind == .cmyk {
                    #expect(simd_abs(try bridge.convert(.zero) - .one).max() <= 2e-15)
                }
            }
        }
    }

    @Test func rejectsOwnedRouteFallback() throws {
        let lab: AppleProfile
        do {
            lab = try AppleProfile.colorSyncNamed(kColorSyncGenericLabProfile.takeUnretainedValue())
        } catch let error as ColorError where error.reason == .missingSystemProfile {
            print("Skipping Generic Lab. \(error.message)")
            return
        }
        let target = try #require(Self.targets().first).encoding
        for blackPoint in [BlackPointMode.off, .iso18619] {
            let options = ConversionOptions(blackPoint: blackPoint, policy: .prismV1)
            let bridge = try SceneBridge(from: lab, to: target, options: options)
            Self.expectUnsupported(bridge, mentioning: "requires the owned")
        }
    }

    @Test(arguments: [BlackPointMode.off, .colorSyncOption])
    func linkedGrayGamma22Qualification(blackPoint: BlackPointMode) throws {
        guard let gray = try Self.loadIfAvailable(.grayGamma22) else { return }
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let levels = (0...1024).map { Float($0) / 1024 }
        let inputs = (levels + [-0.25, 1.25]).map { SIMD4<Float>($0, 7, 8, 9) }
        for intent in RenderingIntent.allCases where SceneBridge.enabledIntents().contains(intent) {
            let options = ConversionOptions(intent: intent, blackPoint: blackPoint)
            for target in try Self.targets() {
                let t = target.encoding
                let bradford = try RGBEncoding(red: t.red, green: t.green, blue: t.blue, tone: t.tone)
                let profile = try AppleProfile(
                    ICCWriter.rgb(bradford, description: "Prism Linear " + target.name, copyright: ""))
                let direct = try ColorConversion.make(from: gray, to: profile, options: options).convert(levels)
                let comparison = try SceneBridge(from: gray, to: bradford, options: options)
                var directErrors = Errors()
                for i in levels.indices {
                    let reference = SIMD3(Double(direct[3 * i]), Double(direct[3 * i + 1]), Double(direct[3 * i + 2]))
                    directErrors.add(try comparison.convert(SIMD4<Double>(inputs[i])), reference: reference)
                }

                let bridge = try SceneBridge(from: gray, to: t, options: options)
                let plan = try #require(bridge.inspectPlan().plan)
                #expect(plan.inputs == 1 && plan.outputs == 3)
                let resources = try MetalResources(MetalProgram(plan), device: device, options: VideoUniforms.compileOptions())
                let gpu = try Self.evaluate(inputs, resources: resources, device: device, queue: queue)
                var metalErrors = Errors()
                for (input, output) in zip(inputs, gpu) {
                    let cpu = try bridge.convert(SIMD4<Double>(input))
                    metalErrors.add(SIMD3(Double(output.x), Double(output.y), Double(output.z)), reference: cpu)
                }
                let label = "\(blackPoint) \(intent) \(target.name)"
                print("LinkedGray22", label, directErrors.summary().max, directErrors.absoluteBelowFloor,
                      directErrors.relativeAboveFloor, metalErrors.summary().max, metalErrors.absoluteBelowFloor,
                      metalErrors.relativeAboveFloor)
                #expect(directErrors.summary().max <= 8e-4, "\(label) direct ColorSync budget")
                #expect(metalErrors.summary().max <= 3e-6, "\(label) Metal budget")
            }
        }
    }

    @Test func frozenV1Samples() throws {
        struct Fixture {
            var source: Source
            var intent: RenderingIntent
            var blackPoint: BlackPointMode
            var input: SIMD4<Double>
            var target: String
            var rgb: SIMD3<Double>
        }
        // System ColorSync profiles named in ColorSyncProfile.h. Inputs are normalized dyadic grid
        // values or the green endpoint. Expected values are measured with the V1 Double reference.
        let mixed: SIMD4<Double> = [0.75, 0.25, 0.5, 0]
        let ink: SIMD4<Double> = [0.75, 0.25, 0.5, 0.125]
        let fixtures = [
            Fixture(source: .sRGB, intent: .perceptual, blackPoint: .off, input: mixed, target: "709",
                    rgb: [0.522502012765211, 0.05088620015312282, 0.21404188429900828]),
            Fixture(source: .adobeRGB, intent: .relativeColorimetric, blackPoint: .off, input: mixed, target: "2020",
                    rgb: [0.47940604970177, 0.09611622603913345, 0.21749925220670022]),
            Fixture(source: .romm, intent: .saturation, blackPoint: .off, input: [0, 1, 0, 0], target: "709",
                    rgb: [-0.727542759764599, 1.2317440115640432, -0.1532996651232507]),
            Fixture(source: .cmyk, intent: .relativeColorimetric, blackPoint: .colorSyncOption, input: ink,
                    target: "ACEScg", rgb: [0.10891300636733349, 0.19780353776642526, 0.20609979846242474]),
            Fixture(source: .cmyk, intent: .relativeColorimetric, blackPoint: .off, input: ink, target: "AWG4",
                    rgb: [0.11738951547735181, 0.19651707962143627, 0.17327351039087655]),
        ]
        let targets = try Self.targets()
        var errors = Errors()
        for fixture in fixtures {
            let target = try #require(targets.first { $0.name == fixture.target }).encoding
            let options = ConversionOptions(intent: fixture.intent, blackPoint: fixture.blackPoint)
            let bridge = try SceneBridge(from: fixture.source.load(), to: target, options: options, behavior: .v1)
            errors.add(try bridge.convert(fixture.input), reference: fixture.rgb)
        }
        // 2e-12 relative above 1/16 and 1.25e-13 absolute below it allow Double evaluation rounding.
        // These bounds also detect a one-Float-ULP change in the linked profile samples in this table.
        print("Fixtures", errors.summary().max, errors.absoluteBelowFloor, errors.relativeAboveFloor)
        #expect(errors.summary().max <= 2e-12)
    }

    @Test func rejectsUnqualifiedOptionsAndTargets() throws {
        let source = try Source.sRGB.load()
        let target = try #require(Self.targets().first).encoding
        for options in [ConversionOptions(blackPoint: .neutralXYZScale), .init(blackPoint: .iso18619),
                        .init(policy: .specification)] {
            let bridge = try SceneBridge(from: source, to: target, options: options)
            Self.expectUnsupported(bridge, mentioning: "ICC policy")
        }
        for blackPoint in [BlackPointMode.colorSyncOption, .neutralXYZScale] {
            let options = ConversionOptions(blackPoint: blackPoint, policy: .prismV1)
            let bridge = try SceneBridge(from: source, to: target, options: options)
            Self.expectUnsupported(bridge, mentioning: String(describing: blackPoint))
        }
        for blackPoint in [BlackPointMode.off, .iso18619] {
            let options = ConversionOptions(intent: .absoluteColorimetric, blackPoint: blackPoint,
                                            policy: .prismV1)
            let bridge = try SceneBridge(from: source, to: target, options: options)
            Self.expectUnsupported(bridge, mentioning: "absoluteColorimetric")
        }
        let invalidTones = try [
            GrayEncoding(transfer: .sRGB, reference: .scene),
            GrayEncoding(transfer: .gamma(1)),
            GrayEncoding(transfer: .gamma(1), range: 16...235, reference: .scene),
            GrayEncoding(transfer: .gamma(1), reference: .scene, referenceWhite: .relative(2)),
            GrayEncoding(transfer: .gamma(1), reference: .scene, referenceWhite: .candelasPerSquareMetre(1)),
        ]
        for tone in invalidTones {
            let invalid = try RGBEncoding(red: target.red, green: target.green, blue: target.blue, tone: tone)
            #expect(throws: ColorError.self) { try SceneBridge(from: source, to: invalid) }
        }
    }

    private static func expectUnsupported(_ bridge: SceneBridge, mentioning text: String) {
        guard case .unsupported(let reason) = bridge.inspectPlan() else {
            Issue.record("Expected unsupported scene bridge, diagnostic mentioning \(text).")
            return
        }
        #expect(reason.contains(text))
        #expect(throws: ColorError.self) { try bridge.convert(.zero) }
    }

    private static func evaluate(
        _ input: [SIMD4<Float>], resources: MetalResources, device: any MTLDevice, queue: any MTLCommandQueue
    ) throws -> [SIMD4<Float>] {
        let length = input.count * MemoryLayout<SIMD4<Float>>.stride
        let buffer = try #require(device.makeBuffer(bytes: input, length: length, options: .storageModeShared))
        let output = try #require(device.makeBuffer(length: length, options: .storageModeShared))
        let command = try #require(queue.makeCommandBuffer())
        let encoder = try #require(command.makeComputeCommandEncoder())
        encoder.setComputePipelineState(resources.samples)
        encoder.setBuffer(buffer, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        resources.bindTables(to: encoder)
        encoder.dispatchThreads(
            .init(width: input.count, height: 1, depth: 1),
            threadsPerThreadgroup: .init(width: resources.samples.threadExecutionWidth, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        try #require(command.status == .completed)
        let result = output.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        return Array(UnsafeBufferPointer(start: result, count: input.count))
    }
}
