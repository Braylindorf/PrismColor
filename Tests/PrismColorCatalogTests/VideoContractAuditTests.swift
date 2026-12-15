@preconcurrency import ColorSync
import Foundation
import PrismColorApple
import PrismColorCore
import Testing
import simd

@testable import PrismColorCatalog

// The video contract (Rule 4, `docs/video.md` "Behavior version"): every public video operation that produces
// numbers takes or is fixed to a `VideoBehaviorVersion`, and frozen input → output fixtures guard it. Operations
// in PrismColorMetal and PrismColorVideo are audited in their own targets' tests.

@Suite struct VideoContractAuditTests {
    // MARK: - Behavior versions

    /// Each call names `behavior: .v1` explicitly, so removing a `behavior:` parameter fails to compile; each type
    /// that stores its version reports it, and each default argument is `.v1`.
    @Test func everyNumericalVideoOperationTakesABehaviorVersion() throws {
        #expect(VideoBehaviorVersion.allCases == [.v1, .v2], "A new version needs its own audit entries and fixtures.")
        let v1 = VideoBehaviorVersion.v1

        // Log curves.
        let ei800 = try #require(LogC3ExposureIndex(800))
        for curve in [LogCurve.sLog3, .logC3(ei800), .logC4, .acesCCT, .davinciIntermediate, .log3G10, .canonLog2,
                      .canonLog3, .blackmagicFilmGen5, .fLog, .fLog2, .nLog, .dLog] {
            #expect(curve.decode(0.4, behavior: v1) == curve.decode(0.4))
            #expect(curve.encode(0.18, behavior: v1) == curve.encode(0.18))
            #expect(curve.decode([0.4], behavior: v1) == curve.decode([0.4]))
            #expect(curve.encode([0.18], behavior: v1) == curve.encode([0.18]))
            #expect(curve.metalExpression(input: "x", encoding: true, behavior: v1)
                    == curve.metalExpression(input: "x", encoding: true))
        }
        #expect(HLGDisplay.systemGamma(peak: 2000, behavior: v1) == HLGDisplay.systemGamma(peak: 2000))

        // Signal math, siting and sources.
        for matrix in [CICPMatrixCoefficients.bt601_525, .bt601_625, .bt709, .bt2020NonConstant] {
            #expect(try YCbCr(matrix: matrix, behavior: v1).encode([0.9, 0.4, 0.1])
                    == YCbCr(matrix: matrix).encode([0.9, 0.4, 0.1]))
        }
        #expect(BT2020ConstantLuminance(behavior: v1).encode([0.9, 0.4, 0.1])
                == BT2020ConstantLuminance().encode([0.9, 0.4, 0.1]))
        for transfer in [CICPTransferCharacteristics.pq, .hlg] {
            #expect(try ICtCp(transfer: transfer, behavior: v1).encode([0.5, 0.25, 0.1])
                    == ICtCp(transfer: transfer).encode([0.5, 0.25, 0.1]))
        }
        #expect(try VideoRangeTransform(range: .narrow, packing: .msbPacked(bits: 10), behavior: v1).decode([0.5, 0.25, 0.75])
                == VideoRangeTransform(range: .narrow, packing: .msbPacked(bits: 10)).decode([0.5, 0.25, 0.75]))
        for location in ChromaLocation.allCases {
            #expect(location.lumaOffset(for: .yuv420, behavior: v1) == location.lumaOffset(for: .yuv420))
        }
        let descriptor = try Self.descriptor(VideoSignalDescription(primaries: .bt709, transfer: .bt709, matrix: .bt709))
        #expect(descriptor.chromaOffset(behavior: v1) == descriptor.chromaOffset())
        #expect(try descriptor.signalStages(behavior: v1).count == descriptor.signalStages().count)
        let planes = try [
            VideoSourcePlane(width: 2, height: 2, components: 1, uInt16: [0x4000, 0x4000, 0x4000, 0x4000]),
            VideoSourcePlane(width: 1, height: 1, components: 2, uInt16: [0x8000, 0x8000]),
        ]
        #expect(try VideoSourceFetch(descriptor: descriptor, planes: planes, behavior: v1).behavior == v1)
        #expect(try VideoSourceFetch(descriptor: descriptor, planes: planes).behavior == v1)
        let signal = VideoSignalDescription(primaries: .bt2020, transfer: .pq, matrix: .bt2020NonConstant)
        #expect(signal.rgbEncoding(behavior: v1) != nil && signal.rgbEncoding() != nil)

        // Rendering: RGC, ACES 2.0, BT.2390, BT.2408, Prism Filmic.
        #expect(GamutCompression.reference(behavior: v1).behavior == v1 && GamutCompression.reference.behavior == v1)
        #expect(try GamutCompression(thresholds: [0.8, 0.8, 0.8], limits: [1.2, 1.2, 1.2], power: 1.2, behavior: v1)
                    .behavior == v1)
        #expect(try ACESAppearanceModel(behavior: v1).behavior == v1)
        #expect(ACESAppearanceModel.outputTransformInput.behavior == v1)
        #expect(try ACESToneScale(peakLuminance: 1000, behavior: v1).behavior == v1)
        #expect(try ACESRenderingTarget(peakLuminance: 100, limitingPrimaries: .ap1, behavior: v1).behavior == v1)
        for preset in ACESOutputPreset.allCases {
            #expect(try ACESOutputTransform.preset(preset, behavior: v1).behavior == v1)
        }
        #expect(try BT2390ToneMap(sourcePeak: 1000, targetPeak: 100, behavior: v1).behavior == v1)
        #expect(BT2408.graphicsWhite(behavior: v1) == BT2408.graphicsWhite())
        #expect(BT2408.graphicsWhiteHLGSignal(behavior: v1) == BT2408.graphicsWhiteHLGSignal())
        #expect(BT2408.pqDisplayLight(fromSDR: [0.5, 0.5, 0.5], behavior: v1) == BT2408.pqDisplayLight(fromSDR: [0.5, 0.5, 0.5]))
        #expect(BT2408.hlgSceneLight(fromSDRDisplay: [0.5, 0.5, 0.5], behavior: v1)
                == BT2408.hlgSceneLight(fromSDRDisplay: [0.5, 0.5, 0.5]))
        #expect(BT2408.hlgSceneLight(fromSDRScene: [0.5, 0.5, 0.5], behavior: v1)
                == BT2408.hlgSceneLight(fromSDRScene: [0.5, 0.5, 0.5]))
        #expect(PrismFilmic.sdr(behavior: v1).behavior == v1)
        #expect(try PrismFilmic.hdr(peak: 1000, behavior: v1).behavior == v1)

        // Interchange: CDL, CLF, .cube, float LUTs and their plans.
        #expect(try CDLParameters(style: .unclamped, behavior: v1).behavior == v1)
        #expect(try CDLParameters(style: .clamped, inverse: true, behavior: v1).behavior == v1)
        let cc = #"<ColorCorrection id="A"><SOPNode><Slope>1 1 1</Slope><Offset>0 0 0</Offset><Power>1 1 1</Power></SOPNode><SATNode><Saturation>1</Saturation></SATNode></ColorCorrection>"#
        #expect(try CDLDocument.read(Data(cc.utf8), style: .clamped, behavior: v1).corrections[0].parameters.behavior == v1)
        let clf = try CLFProcessList(xml: #"""
            <?xml version="1.0" encoding="UTF-8"?>
            <ProcessList id="audit" compCLFversion="3.0">
            <Log inBitDepth="32f" outBitDepth="32f" style="log10"></Log>
            <Exponent inBitDepth="32f" outBitDepth="32f" style="basicFwd"><ExponentParams exponent="2.2"/></Exponent>
            </ProcessList>
            """#)
        for stage in try clf.transformPlan(behavior: v1).stages {
            switch stage {
            case .clfLog(let curve): #expect(curve.behavior == v1)
            case .clfExponent(let curve): #expect(curve.behavior == v1)
            default: Issue.record("Unexpected CLF stage")
            }
        }
        let cube = try CubeLUT(text: "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n")
        #expect(try cube.transformPlan(interpolation: .tetrahedral, behavior: v1).stages.count == 1)
        let table = try FloatLookupTable(cube: FloatLookupTable.Cube(
            gridSize: 2, samples: [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]]))
        #expect(table.apply([0.25, 0.5, 0.75], behavior: v1) == table.apply([0.25, 0.5, 0.75]))
        #expect(table.apply([SIMD3<Float>(0.25, 0.5, 0.75)], behavior: v1) == table.apply([SIMD3<Float>(0.25, 0.5, 0.75)]))

        // Grading spaces and scopes.
        for space in [GradingSpace.oklab(.rec709), .oklch(.rec2020), .hsl, .hsv] {
            #expect(GradingSpaceConversion(space, behavior: v1).behavior == v1)
            #expect(GradingSpaceConversion(space, inverse: true).behavior == v1)
        }
        #expect(try LiftGammaGain(gain: [1.1, 1, 0.9], behavior: v1).behavior == v1 && LiftGammaGain.identity.behavior == v1)
        #expect(ZoneMasks.standard(behavior: v1).behavior == v1 && ZoneMasks.standard.behavior == v1)
        #expect(try ZoneMasks(shadowsToMidtones: -4 ... -1, midtonesToHighlights: 1...3, highlightsToSpecular: 3.5...5,
                              behavior: v1).behavior == v1)
        let raster = try VideoScopes.Raster(width: 64, height: 64)
        #expect(raster.bin(at: [0.5, 0.5], behavior: v1) == raster.bin(at: [0.5, 0.5]))
        let waveform = try VideoScopes.Waveform(raster: raster, layout: .luma, matrix: .bt709, behavior: v1)
        #expect(waveform.values(for: .rgb([0.5, 0.5, 0.5])) != nil)
        let vectorscope = try VideoScopes.Vectorscope(size: 64, matrix: .bt2020NonConstant, behavior: v1)
        #expect(vectorscope.chroma(for: .rgb([0.5, 0.25, 0.1])) != nil)
        let chart = VideoScopes.ChromaticityChart(raster: raster, diagram: .xy, encoding: ColorPipeline.linearRec2020,
                                                  behavior: v1)
        #expect(chart.gamutTriangle() != nil)
        for bar in VideoScopes.ColorBar.allCases {
            #expect(bar.rgb(level: .percent75, behavior: v1) == bar.rgb(level: .percent75))
        }
        #expect(VideoScopes.FalseColor.bands(behavior: v1).count == VideoScopes.FalseColor.bands().count)
        #expect(VideoScopes.FalseColor.band(for: 0.18, behavior: v1)?.region == VideoScopes.FalseColor.band(for: 0.18)?.region)

        // ColorPipeline and the ICC → scene bridge.
        let slog3 = try #require(Self.encoding("camera.slog3-sgamut3"))
        for display in ColorPipeline.PresetDisplay.allCases {
            #expect(try ColorPipeline.aces(source: .scene(slog3), display: display, behavior: v1).behavior == v1)
            #expect(try ColorPipeline.wideGamut(source: .scene(slog3), display: display, behavior: v1).behavior == v1)
        }
        #expect(try ColorPipeline(source: .scene(slog3), workingSpace: ColorPipeline.acesCG, view: .bypass,
                                  display: .export(ColorPipeline.aces2065_1), behavior: v1).behavior == v1)
        guard case .aces(let view) = try ColorPipeline.ViewTransform.aces(.rec709D65_100nit_in_Rec709D65_BT1886, behavior: v1)
        else { Issue.record("Expected an ACES view"); return }
        #expect(view.behavior == v1)
        #expect(ColorPipeline.edrSDRWhite(behavior: v1) == ColorPipeline.edrSDRWhite())
        #expect(SceneBridge.enabledIntents(behavior: v1) == SceneBridge.enabledIntents())
        let srgbName = try #require(kColorSyncSRGBProfile)
        let srgb = try AppleProfile.colorSyncNamed(srgbName.takeUnretainedValue())
        #expect(try SceneBridge(from: srgb, to: ColorPipeline.acesCG, behavior: v1).behavior == v1)
        #expect(try SceneBridge(from: srgb, to: ColorPipeline.acesCG).behavior == v1)
    }

    // MARK: - Frozen fixtures the audit adds

    /// The fixed video transfer functions (`TransferFunction` is the ICC-era contract; `.log` evaluates `.v1`),
    /// in `Double` and the `Float` batch path, bit for bit.
    @Test func frozenVideoTransferFunctions() {
        let pqCodes = [0, 0.1, 0.25, 0.5, 0.58, 0.75, 1.0], pqLight = [0.005, 1, 100, 203, 1000, 10000]
        let pq = TransferFunction.pq
        #expect(pqCodes.map(pq.decode) == [
            0.0, 0.3245655914644875, 5.154176009833007, 92.24570899406527, 201.66626217692374, 983.3778555870275,
            10000.0,
        ])
        #expect(pqLight.map(pq.encode) == [
            0.015076399042367938, 0.14994573210018022, 0.508078421517399, 0.5806888810416109, 0.751827096247041, 1.0,
        ])
        #expect(pq.decode(pqCodes.map(Float.init)) == [0.0, 0.32456708, 5.154206, 92.24369, 201.66643, 983.3812, 10000.0])
        #expect(pq.encode(pqLight.map(Float.init)) == [0.015076495, 0.14994545, 0.50807786, 0.5806903, 0.7518294, 1.0])

        let hlgCodes = [0, 0.25, 0.5, 0.75, 1.0, 1.1], hlgLight = [0, 1.0 / 12, 0.265, 0.5, 1, 1.5]
        let hlg = TransferFunction.hlg
        #expect(hlgCodes.map(hlg.decode) == [
            0.0, 0.020833333333333332, 0.08333333333333333, 0.26496256042100724, 1.0000000269348075, 1.7314666496124762,
        ])
        #expect(hlgLight.map(hlg.encode) == [
            0.0, 0.5, 0.7500277520309471, 0.8716434708741772, 0.9999999950661305, 1.0739530850318557,
        ])
        #expect(hlg.decode(hlgCodes.map(Float.init)) == [0.0, 0.020833334, 0.083333336, 0.26496258, 1.0000001, 1.7314672])
        #expect(hlg.encode(hlgLight.map(Float.init)) == [0.0, 0.5, 0.7500277, 0.8716434, 1.0, 1.0739532])

        let vCodes = [0, 0.125, 0.181, 0.42331145, 0.6, 1.0], vLight = [-0.01, 0, 0.005, 0.18, 0.9, 10]
        let vLog = TransferFunction.vLog
        #expect(vCodes.map(vLog.decode) == [
            -0.022321428571428572, 0.0, 0.010000055577655825, 0.18000000223094215, 1.0085210359700107, 46.08552795674034,
        ])
        #expect(vLight.map(vLog.encode) == [
            0.069, 0.125, 0.153, 0.42331144876013616, 0.5881674381544377, 0.8398115274504979,
        ])
        #expect(vLog.decode(vCodes.map(Float.init)) == [-0.02232143, 0.0, 0.010000059, 0.18000004, 1.0085213, 46.085537])
        #expect(vLog.encode(vLight.map(Float.init)) == [0.069000006, 0.125, 0.153, 0.4233114, 0.5881674, 0.8398115])

        let signal = [-0.05, 0, 0.04, 0.5, 1, 1.1], linear = [-0.01, 0, 0.01, 0.18, 1, 1.2]
        #expect(signal.map(TransferFunction.bt2020TwelveBit.decode) == [
            -0.011111111111111112, 0.0, 0.008888888888888889, 0.25972082705550537, 1.0, 1.2134609093985864,
        ])
        #expect(linear.map(TransferFunction.bt2020TwelveBit.encode) == [
            -0.045, 0.0, 0.045, 0.4088464024935037, 1.0, 1.093994911500999,
        ])
        #expect(signal.map(TransferFunction.bt709.decode) == [
            -0.011111111111111112, 0.0, 0.008888888888888889, 0.25958940050628576, 1.0, 1.213522287725522,
        ])
        #expect(linear.map(TransferFunction.bt709.encode) == [
            -0.045, 0.0, 0.045, 0.4090077288641504, 1.0, 1.093969260201581,
        ])
    }

    /// The BT.2100 HLG OOTF and system gamma, bit for bit.
    @Test func frozenHLGDisplay() {
        let scene = SIMD3(0.1, 0.5, 0.9)
        #expect(HLGDisplay.display(scene, peak: 1000, gamma: 1.2)
                == SIMD3(84.01718847428913, 420.0859423714456, 756.154696268602))
        #expect(HLGDisplay.scene(SIMD3(50, 200, 600), peak: 1000, gamma: 1.2)
                == SIMD3(0.06627909313891221, 0.26511637255564885, 0.7953491176669465))
        #expect([400.0, 1000, 2000, 4000, 10000].map { HLGDisplay.systemGamma(peak: $0) } == [
            1.0328651963577442, 1.2, 1.326432598178872, 1.4811851999999999, 1.702315536266557,
        ])
        let gamma2000 = HLGDisplay.systemGamma(peak: 2000) ?? .nan
        #expect(HLGDisplay.display(scene, peak: 2000, gamma: gamma2000)
                == SIMD3(150.51732101992403, 752.5866050996201, 1354.6558891793163))
    }

    /// Y′CbCr matrices, range decoding, BT.2020 constant luminance, ICtCp and a source's signal stages, bit for
    /// bit. `YCbCrTests` checks the same math against published values within code-value budgets.
    @Test func frozenSignalMath() throws {
        let rgb = SIMD3(0.9, 0.4, 0.1), signal = SIMD3(0.5, -0.1, 0.2)
        let ycc: [(CICPMatrixCoefficients, SIMD3<Double>, SIMD3<Double>)] = [
            (.bt601_525, [0.5153, -0.23436794582392778, 0.2743937232524965], [0.7804, 0.3915863713798979, 0.3228]),
            (.bt601_625, [0.5153, -0.23436794582392778, 0.2743937232524965], [0.7804, 0.3915863713798979, 0.3228]),
            (.bt709, [0.48464, -0.20728605302866998, 0.26375412750825505],
             [0.8149599999999999, 0.42510757270693517, 0.31444]),
            (.bt2020NonConstant, [0.51356, -0.21981503135962588, 0.2620642886206429],
             [0.79492, 0.40218468731563417, 0.31185999999999997]),
        ]
        for (matrix, encoded, decoded) in ycc {
            let transform = try YCbCr(matrix: matrix)
            #expect(transform.encode(rgb) == encoded, "\(matrix.rawValue)")
            #expect(transform.decode(signal) == decoded, "\(matrix.rawValue)")
        }

        let read = SIMD3(0.5, 0.25, 0.75), nominal = SIMD3(1, -0.5, 0.5)
        let narrow10: (SIMD3<Double>, SIMD3<Double>) = (
            [0.5114066067351598, -0.28571864536830355, 0.28570120675223215],
            [0.9179827573052567, 0.06250095368886854, 0.9375143053330282])
        let ranges: [(VideoSignalRange, SamplePacking, SIMD3<Double>, SIMD3<Double>)] = [
            (.narrow, .msbPacked(bits: 10), narrow10.0, narrow10.1),
            (.full, .native(bits: 8), [0.5, -0.2519607843137255, 0.24803921568627452],
             [1.0, 0.00196078431372549, 1.0019607843137255]),
            (.narrow, .native(bits: 12), [0.5112728310502284, -0.28578404017857145, 0.28550502232142855],
             [0.9181929181929182, 0.06251526251526252, 0.9377289377289377]),
            (.narrow, .native(bits: 16), narrow10.0, narrow10.1),
            (.full, .normalizedFloat, read, nominal),
        ]
        for (range, packing, decoded, encoded) in ranges {
            let transform = try VideoRangeTransform(range: range, packing: packing)
            #expect(transform.decode(read) == decoded, "\(range) \(packing)")
            #expect(transform.encode(nominal) == encoded, "\(range) \(packing)")
        }

        let cl = BT2020ConstantLuminance()
        #expect(cl.encode(rgb) == SIMD3(0.5693127131321786, -0.24187096776609227, 0.33274042999143016))
        #expect(cl.decode(signal) == SIMD3(0.698765919053683, 0.41309830960786464, 0.30596566943658987))

        let ictcpSignal = SIMD3(0.5, 0.02, -0.03)
        let pq = try ICtCp(transfer: .pq)
        #expect(pq.encode([100, 50, 10]) == SIMD3(0.4586408065752814, -0.15776046154935666, 0.11425574015732325))
        #expect(pq.decode(ictcpSignal) == SIMD3(76.41583933362526, 96.31734329255028, 115.90792202333067))
        let hlg = try ICtCp(transfer: .hlg)
        #expect(hlg.encode([0.5, 0.25, 0.1]) == SIMD3(0.7787441469404586, -0.12071024884233786, 0.1122071855421423))
        #expect(hlg.decode(ictcpSignal) == SIMD3(0.07245974158870039, 0.08615569507099594, 0.09933076717500601))

        // Signal stages as Float bit patterns: 10-bit MSB-packed narrow BT.2020 NCL, and native 10-bit BT.2020 CL.
        func rows(_ stage: TransformStage) -> [[UInt32]]? {
            guard case .matrix(let a, let b, let c) = stage else { return nil }
            return [a, b, c].map { row in (0..<4).map { row[$0].bitPattern } }
        }
        let ncl = try Self.descriptor(VideoSignalDescription(primaries: .bt2020, transfer: .pq, matrix: .bt2020NonConstant))
            .signalStages()
        #expect(ncl.count == 1)
        #expect(rows(ncl[0]) == [
            [0x3f959f90, 0xa2d8e885, 0x3fd7b5aa, 0xbf6a6a86],
            [0x3f959f90, 0xbe40923c, 0xbf2728b7, 0x3eb1e615],
            [0x3f959f90, 0x40099bdf, 0x247b4ede, 0xbf92f66b],
        ])
        let constant = try VideoSourceDescriptor(
            pixelFormat: 0, width: 2, height: 2, layout: .biPlanarYCbCr, chroma: .yuv444, packing: .native(bits: 10),
            signal: VideoSignalDescription(primaries: .bt2020, transfer: .bt2020TenBit, matrix: .bt2020Constant),
            hasAlpha: false
        ).signalStages()
        #expect(constant.count == 2)
        #expect(rows(constant[0]) == [
            [0x3f957abd, 0, 0, 0xbd95a025], [0, 0x3f922492, 0, 0xbf124925], [0, 0, 0x3f922492, 0xbf124925],
        ])
        guard constant.count == 2, case .constantLuminance(inverse: true) = constant[1] else {
            Issue.record("Expected the inverse constant-luminance stage.")
            return
        }
    }

    // MARK: - CICP → RGBEncoding

    /// Catalog entries whose encoding a CICP description names. The suffixed PQ entries differ from the
    /// unsuffixed ones only in reference white, which H.273 does not carry; V-Log has no H.273 transfer.
    static let cicpEntries: [(id: String, signal: VideoSignalDescription)] = {
        func d(_ p: UInt8, _ t: UInt8, _ m: UInt8, gamma: Double? = nil) -> VideoSignalDescription {
            VideoSignalDescription(
                primaries: CICPColorPrimaries(rawValue: p), transfer: CICPTransferCharacteristics(rawValue: t),
                matrix: CICPMatrixCoefficients(rawValue: m), range: m == 0 ? .full : .narrow, gammaLevel: gamma)
        }
        var entries: [(String, VideoSignalDescription)] = [
            ("video.709-pq", d(1, 16, 1)), ("video.p3-d65-pq", d(12, 16, 0)), ("video.p3-dci-pq", d(11, 16, 0)),
            ("video.2100-pq", d(9, 16, 9)),
            ("rgb.bt709", d(1, 1, 1)), ("rgb.bt709", d(1, 6, 6)), ("rgb.bt2020", d(9, 14, 9)), ("rgb.bt2020", d(9, 1, 9)),
            ("rgb.srgb", d(1, 13, 0)), ("rgb.display-p3", d(12, 13, 0)), ("rgb.image-p3", d(12, 13, 0)),
            ("rgb.709-24", d(1, 2, 1, gamma: 2.4)), ("rgb.2020-24", d(9, 2, 9, gamma: 2.4)),
            ("rgb.601-ntsc-24", d(6, 2, 6, gamma: 2.4)), ("rgb.601-pal-24", d(5, 2, 5, gamma: 2.4)),
            ("rgb.p3-d65-24", d(12, 2, 0, gamma: 2.4)), ("rgb.p3-d65-26", d(12, 2, 0, gamma: 2.6)),
            ("rgb.p3-dci-26", d(11, 2, 0, gamma: 2.6)),
            ("scene.rec709-linear", d(1, 8, 0)), ("scene.p3-d65-linear", d(12, 8, 0)),
            ("scene.rec2020-linear", d(9, 8, 0)),
        ]
        for level in [100, 203, 300, 1000] { entries.append(("video.2100-hlg-w\(level)", d(9, 18, 9))) }
        for percent in [63, 75, 81, 100] {
            entries.append(("video.2100-hlg-scene-w\(percent)", d(9, 18, 9)))
            entries.append(("video.709-hlg-scene-w\(percent)", d(1, 18, 1)))
        }
        return entries
    }()

    @Test func cicpDescriptionsMapToTheirCatalogEncodings() throws {
        for (id, signal) in Self.cicpEntries {
            let catalog = try #require(Self.encoding(id), "\(id)")
            let mapped = try #require(signal.rgbEncoding(), "\(id)")
            #expect(Self.sameEncoding(mapped, catalog), "\(id) \(signal.iccCICP)")
            // The full-range flag and chroma location do not change the encoding.
            var other = signal
            other.range = signal.range == .full ? .narrow : .full
            other.chromaLocation = .topLeft
            #expect(other.rgbEncoding().map { Self.sameEncoding($0, catalog) } == true, "\(id)")
        }
        // Every typed video entry is covered, except the suffixed PQ whites and V-Log.
        let covered = Set(Self.cicpEntries.map(\.id))
        for entry in ProfileCatalog.entries where entry.id.hasPrefix("video.") && !covered.contains(entry.id) {
            #expect(entry.id.contains("-pq-w") || entry.id == "video.709-vlog", "\(entry.id)")
            guard entry.id.contains("-pq-w") else { continue }
            let base = String(entry.id[..<(entry.id.range(of: "-pq-w")?.lowerBound ?? entry.id.endIndex)]) + "-pq"
            let unsuffixed = try #require(Self.cicpEntries.first { $0.id == base }, "\(entry.id) → \(base)")
            let mapped = try #require(unsuffixed.signal.rgbEncoding())
            let catalog = try #require(Self.encoding(entry.id))
            let level = try #require(Double(entry.id[(entry.id.range(of: "-pq-w")?.upperBound ?? entry.id.endIndex)...]))
            #expect(catalog.tone.referenceWhite == .candelasPerSquareMetre(level), "\(entry.id)")
            let rewhited = try RGBEncoding(
                red: mapped.red, green: mapped.green, blue: mapped.blue,
                tone: GrayEncoding(white: mapped.tone.white, transfer: .pq, reference: .display,
                                   referenceWhite: catalog.tone.referenceWhite))
            #expect(Self.sameEncoding(rewhited, catalog), "\(entry.id)")
        }
    }

    @Test func cicpCodePointsTheEngineDoesNotModelMapToNil() {
        let modeled = VideoSignalDescription(primaries: .bt709, transfer: .bt709, matrix: .bt709)
        #expect(modeled.rgbEncoding() != nil)
        for primaries in [CICPColorPrimaries.unspecified, .bt470M, .genericFilm, .xyz, .p22,
                          CICPColorPrimaries(rawValue: 0), CICPColorPrimaries(rawValue: 200)] {
            var signal = modeled
            signal.primaries = primaries
            #expect(signal.rgbEncoding() == nil, "primaries \(primaries.rawValue)")
        }
        for transfer in [CICPTransferCharacteristics.unspecified, .gamma22, .gamma28, .smpte240M, .log100, .log316,
                         .iec61966_2_4, .bt1361, .smpte428, CICPTransferCharacteristics(rawValue: 0),
                         CICPTransferCharacteristics(rawValue: 200)] {
            var signal = modeled
            signal.transfer = transfer
            #expect(signal.rgbEncoding() == nil, "transfer \(transfer.rawValue)")
        }
        for matrix in [CICPMatrixCoefficients.unspecified, .fcc, .smpte240M, .yCgCo, .smpte2085, .chromaticityNonConstant,
                       .chromaticityConstant, .iCtCp, .iptC2, .yCgCoRe, .yCgCoRo, CICPMatrixCoefficients(rawValue: 200)] {
            var signal = modeled
            signal.matrix = matrix
            #expect(signal.rgbEncoding() == nil, "matrix \(matrix.rawValue)")
        }
        for gamma in [nil, 0, -2.4, .nan, .infinity] as [Double?] {
            var signal = modeled
            signal.transfer = .unspecified
            signal.gammaLevel = gamma
            #expect(signal.rgbEncoding() == nil, "gamma \(String(describing: gamma))")
        }
        // A specified transfer governs; a gamma level beside it is ignored.
        var tagged = modeled
        tagged.gammaLevel = 2.4
        #expect(tagged.rgbEncoding()?.tone.transfer == .bt709)
    }

    /// The mapped encoding passes `ColorPipeline`'s `.video` source checks; a PQ or HLG tag rejects any other
    /// declared transfer.
    @Test func cicpEncodingsPassColorPipelineVideoSourceChecks() throws {
        let signals = Self.cicpEntries.map(\.signal) + [
            VideoSignalDescription(primaries: .bt2020, transfer: .bt2020TwelveBit, matrix: .bt2020Constant),
            VideoSignalDescription(primaries: .bt601_525, transfer: .bt601, matrix: .bt601_525),
            VideoSignalDescription(primaries: .bt601_625, transfer: .bt709, matrix: .bt601_625),
        ]
        for signal in signals {
            let encoding = try #require(signal.rgbEncoding())
            let descriptor = try Self.descriptor(signal)
            let pipeline = try ColorPipeline(source: .video(descriptor, encoding: encoding), workingSpace: encoding,
                                             view: .bypass, display: .export(encoding))
            #expect(pipeline.videoSource == descriptor)
            for other in signals {
                let declared = try #require(other.rgbEncoding())
                let mismatch = [CICPTransferCharacteristics.pq, .hlg].contains(signal.transfer)
                    && declared.tone.transfer != encoding.tone.transfer
                do {
                    _ = try ColorPipeline(source: .video(descriptor, encoding: declared), workingSpace: declared,
                                          view: .bypass, display: .export(declared))
                    #expect(!mismatch, "\(signal.iccCICP) declared as \(other.iccCICP)")
                } catch {
                    guard case .videoSource = error else {
                        Issue.record("\(signal.iccCICP) declared as \(other.iccCICP): \(error)")
                        continue
                    }
                    #expect(mismatch, "\(signal.iccCICP) declared as \(other.iccCICP)")
                }
            }
        }
    }

    // MARK: - Catalog consistency

    @Test func pipelineEncodingsEqualTheCatalogSceneSpaces() throws {
        for (encoding, id) in [
            (ColorPipeline.acesCG, "scene.acescg"), (ColorPipeline.acesCCT, "scene.acescct"),
            (ColorPipeline.aces2065_1, "scene.aces2065-1"), (ColorPipeline.linearRec2020, "scene.rec2020-linear"),
        ] {
            let catalog = try #require(Self.encoding(id))
            #expect(encoding.red == catalog.red && encoding.green == catalog.green && encoding.blue == catalog.blue, "\(id)")
            #expect(encoding.tone.white == catalog.tone.white, "\(id)")
            #expect(encoding.adaptation == catalog.adaptation, "\(id)")
            #expect(encoding.tone.transfer == catalog.tone.transfer, "\(id)")
            #expect(encoding.tone.range == catalog.tone.range, "\(id)")
            #expect(encoding.tone.reference == catalog.tone.reference, "\(id)")
            #expect(encoding.tone.referenceWhite == catalog.tone.referenceWhite, "\(id)")
            #expect(encoding.toD50 == catalog.toD50, "\(id)")
        }
    }

    // MARK: - HDR and log qualification

    /// The typed PQ, HLG and V-Log entries take 16- and 32-bit float samples for assignment, conversion and
    /// export; every integer decision, document creation and display stay as they were. A resolution takes the
    /// entry's decision.
    @Test func verifiedVideoEntriesQualifyForFloatSamples() throws {
        let resolver = CatalogResolver(files: [])
        var counts: [VerifiedVideoSignal: Int] = [:]
        for entry in ProfileCatalog.entries {
            guard case .generated(_, .video(let video)) = entry.provenance else {
                #expect(entry.verifiedVideoSignal == nil, "\(entry.id)")
                continue
            }
            let transfer = video.signal.tone.transfer
            let expectedSignal: VerifiedVideoSignal? = switch transfer {
            case .pq: .pq
            case .hlg: .hlg
            case .vLog, .log: .log
            default: nil
            }
            #expect(entry.verifiedVideoSignal == expectedSignal, "\(entry.id)")
            let resolution = resolver.resolve(entry)
            #expect(resolution.verifiedVideoSignal == expectedSignal, "\(entry.id)")
            guard entry.id.hasPrefix("video.") else { continue }
            counts[expectedSignal ?? .log, default: 0] += 1
            for format in SampleFormat.allCases {
                for operation in ProfileOperation.allCases {
                    let float = format.isFloat && [.assign, .convertTo, .export].contains(operation)
                    let decision = profileCapability(entry, mode: .rgb, format: format, operation: operation)
                    #expect((decision == .allowed) == (operation == .openPreserving || float),
                            "\(entry.id) \(format) \(operation)")
                    #expect(profileCapability(resolution, mode: .rgb, format: format, operation: operation) == decision)
                    #expect(profileCapability(entry, mode: .gray, format: format, operation: operation) != .allowed)
                    if let depth = [8, 16, 32].first(where: { SampleFormat(documentDepth: $0) == format }) {
                        #expect(profileCapability(entry, mode: .rgb, depth: depth, operation: operation) == decision)
                    }
                }
            }
        }
        #expect(counts == [.pq: 14, .hlg: 12, .log: 1])
    }

    /// The verified signal qualifies only `.extended` RGB for float formats. ICC profiles are never verified.
    @Test func verifiedSignalChangesOnlyExtendedFloatDecisions() throws {
        struct Subject: ProfileCapabilitySource {
            let colorModel: ProfileColorModel
            let representation: ProfileRepresentation
            let verifiedVideoSignal: VerifiedVideoSignal?
        }
        let kinds: [ProfileRepresentation] = [
            .standard, .linear, .extended(qualified: true), .extended(qualified: false), .scene(.linear), .scene(.log),
            .unavailable("Absent"),
        ]
        for mode in [ProfileColorModel.gray, .rgb, .cmyk] {
            for kind in kinds {
                let plain = Subject(colorModel: mode, representation: kind, verifiedVideoSignal: nil)
                for signal in [VerifiedVideoSignal.pq, .hlg, .log] {
                    let verified = Subject(colorModel: mode, representation: kind, verifiedVideoSignal: signal)
                    for format in SampleFormat.allCases {
                        for operation in ProfileOperation.allCases {
                            let before = profileCapability(plain, mode: mode, format: format, operation: operation) == .allowed
                            let after = profileCapability(verified, mode: mode, format: format, operation: operation) == .allowed
                            var changes = false
                            if case .extended = kind, mode == .rgb, format.isFloat,
                               [.assign, .convertTo, .export].contains(operation) { changes = true }
                            #expect((before != after) == changes, "\(mode) \(kind) \(format) \(operation)")
                            if changes { #expect(after) }
                        }
                    }
                }
            }
        }
        let rgb = try RGBEncoding(red: .init(0.64, 0.33), green: .init(0.30, 0.60), blue: .init(0.15, 0.06),
                                  tone: GrayEncoding(transfer: .gamma(2.4)))
        let profile = try ICCWriter.rgb(rgb, description: "Rec.709 PQ", copyright: "Test fixture")
        #expect(profile.verifiedVideoSignal == nil)
    }

    // MARK: - Helpers

    static func encoding(_ id: String) -> RGBEncoding? {
        guard let entry = ProfileCatalog.entry(id: id), case .generated(_, let definition) = entry.provenance else {
            return nil
        }
        switch definition {
        case .working(.rgb(let rgb)): return rgb
        case .video(let video): return video.signal
        default: return nil
        }
    }

    static func sameEncoding(_ a: RGBEncoding, _ b: RGBEncoding) -> Bool {
        a.red == b.red && a.green == b.green && a.blue == b.blue && a.adaptation == b.adaptation
            && a.tone.white == b.tone.white && a.tone.transfer == b.tone.transfer && a.tone.range == b.tone.range
            && a.tone.reference == b.tone.reference && a.tone.referenceWhite == b.tone.referenceWhite
            && a.toD50 == b.toD50
    }

    /// A 2×2 frame for `signal`: float RGBA for the identity matrix, 10-bit MSB-packed 4:2:0 otherwise.
    static func descriptor(_ signal: VideoSignalDescription) throws -> VideoSourceDescriptor {
        var signal = signal
        if signal.matrix == .identity {
            signal.range = .full
            return try VideoSourceDescriptor(
                pixelFormat: 0, width: 2, height: 2, layout: .interleavedRGBA, chroma: .yuv444,
                packing: .normalizedFloat, signal: signal, hasAlpha: true)
        }
        return try VideoSourceDescriptor(
            pixelFormat: 0, width: 2, height: 2, layout: .biPlanarYCbCr, chroma: .yuv420, packing: .msbPacked(bits: 10),
            signal: signal, hasAlpha: false)
    }
}

/// H.273 Table 2 gives primaries 6 and 7 the same chromaticities, so they map to the same encoding.
@Test func smpte240MPrimariesMapLikeSMPTE170M() throws {
    let bt601 = VideoSignalDescription(primaries: .bt601_525, transfer: .bt709, matrix: .bt601_525)
    var smpte240 = bt601
    smpte240.primaries = .smpte240M
    let a = try #require(bt601.rgbEncoding()), b = try #require(smpte240.rgbEncoding())
    #expect(a.toD50 == b.toD50 && a.fromD50 == b.fromD50)
}

/// A video source derived from its CICP description builds exactly the plan of the explicitly declared form.
@Test func derivedVideoSourceMatchesDeclaredEncoding() throws {
    // HLG is relative scene light, so it enters a scene working space directly.
    let signal = VideoSignalDescription(primaries: .bt2020, transfer: .hlg, matrix: .bt2020NonConstant, range: .narrow)
    let descriptor = try VideoSourceDescriptor(pixelFormat: 0, width: 4, height: 4, layout: .biPlanarYCbCr, chroma: .yuv420,
                                               packing: .msbPacked(bits: 10), signal: signal, hasAlpha: false)
    let encoding = try #require(signal.rgbEncoding())
    let view = ColorPipeline.ViewTransform.prismFilmic(PrismFilmic.sdr())
    let derived = try ColorPipeline(source: .video(descriptor), workingSpace: ColorPipeline.linearRec2020, view: view,
                                    display: .rec709BT1886()).plan
    let declared = try ColorPipeline(source: .video(descriptor, encoding: encoding), workingSpace: ColorPipeline.linearRec2020,
                                     view: view, display: .rec709BT1886()).plan
    for sample in [SIMD4<Double>(0.1, 0.4, 0.7, 1), SIMD4(0.5, 0.5, 0.5, 1), SIMD4(0.9, 0.2, 0.05, 1)] {
        #expect(try derived.referenceEvaluate(sample) == declared.referenceEvaluate(sample))
    }
    var untagged = signal
    untagged.primaries = .genericFilm
    let unmodeled = try VideoSourceDescriptor(pixelFormat: 0, width: 4, height: 4, layout: .biPlanarYCbCr, chroma: .yuv420,
                                              packing: .msbPacked(bits: 10), signal: untagged, hasAlpha: false)
    #expect(throws: ColorPipelineError.self) { try ColorPipeline.Source.video(unmodeled) }
}
