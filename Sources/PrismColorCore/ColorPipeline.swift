import Foundation
import simd

// A scene-to-display (or scene-to-export) color pipeline compiled to one `TransformPlan`.
//
// The pipeline composes existing, verified stages only: `EncodingConversion` plans between declared
// `RGBEncoding`s, the ACES Reference Gamut Compression, caller looks (ASC CDL, float LUTs, compiled `.cube` or
// CLF plans, any grade plan), one view transform (ACES 2.0 Output Transform, Prism Filmic or the BT.2390 EETF)
// and optional display gamut mapping before the display encoding. The CPU `Double` reference
// (`TransformPlan.referenceEvaluate`), the fused Metal kernels (`MetalProgram`, `FusedVideoKernel`) and, when
// every stage fits it, the uber kernel run the same plan.

/// A slot of a `ColorPipeline`, as its errors name it.
public enum ColorPipelineSlot: Hashable, Sendable {
    case source, gamutCompression, cdl, lut, grade, view, displayGamutMapping, display
}

/// Why a `ColorPipeline` cannot be built. Slot checks run before any stage is built; `.planTooLong` and
/// `.invalidStage` from a conversion or the final plan come from composing, before any GPU work.
public enum ColorPipelineError: Error, Hashable, Sendable {
    /// The domain entering `slot` cannot be reached from the domain before it: one is scene-referred and the
    /// other display-referred, or one carries relative and the other absolute luminance. Also thrown when a
    /// look's hue curves or OKLCh qualifier run in an encoding other than the linear RGB they take.
    case incompatibleEncodings(ColorPipelineSlot)
    /// Scene-referred light, or a PQ or HLG source on an SDR display, reaches a display encoding with the
    /// `.bypass` view. Select a view transform.
    case missingViewTransform
    /// A slot's plan has the wrong channel counts: looks take and return three channels, a source plan takes
    /// one to fifteen and returns three, and display stages take three and return three or four.
    case slotWidth(ColorPipelineSlot, inputs: Int, outputs: Int)
    /// The composed plan has more stages than `ColorPipeline.maximumStages`.
    case planTooLong(stages: Int, limit: Int)
    /// The view's peak luminance exceeds the display encoding's peak, in cd/m².
    case viewPeakExceedsDisplay(viewPeak: Double, displayPeak: Double)
    /// The ACES 2.0 Output Transform encodes for a different display than the selected one.
    case acesEncodingMismatch(ACESDisplayEncoding)
    /// A stage value was built for a different `VideoBehaviorVersion` than the pipeline's.
    case behaviorMismatch(ColorPipelineSlot)
    /// A display parameter is invalid; the message names it.
    case invalidDisplay(String)
    /// The video descriptor has no signal decode, or its CICP transfer contradicts the declared encoding.
    case videoSource(String)
    /// A stage or conversion in `slot` was rejected; the message is the underlying diagnostic.
    case invalidStage(ColorPipelineSlot, String)
}

/// Source → working space → optional ACES Reference Gamut Compression → looks (CDL, LUT, grade) → view
/// transform → optional display gamut mapping → display or export encoding, compiled to one `TransformPlan` (`plan`).
///
/// Domains at each boundary:
/// - **Source**: `.scene` takes straight code values in its encoding; `.video` takes the straight R′G′B′ that
///   the source fetch and `descriptor.signalStages()` deliver (the fused kernel runs both ahead of the plan);
///   `.plan` takes whatever the caller's plan takes and ends in the stated encoding (for an ICC asset, linear
///   working-space RGB from `SceneBridge`).
/// - **Working space** and every slot: the slot's `RGBEncoding`. The pipeline converts from the current
///   domain straight into the next slot's encoding with `EncodingConversion`; a slot whose encoding is the
///   current one adds no conversion. Reference Gamut Compression runs on linear ACEScg (`acesCG`).
/// - **View**: ACES 2.0 takes linear AP0 (`aces2065_1`) and returns display-linear RGB in its encoding
///   primaries in cd/m²; Prism Filmic takes scene-linear BT.2020 (`linearRec2020`) and returns display-linear
///   BT.2020 in cd/m²; BT.2390 takes and returns display-linear BT.2020 in cd/m². `.bypass` keeps the domain.
/// - **Display gamut mapping**: forward compression in the target's linear RGB, in the target's luminance
///   units. On by default for Prism Filmic and BT.2390 to Rec.709 or Display P3, including P3 EDR.
/// - **Display**: the display signal, the extended-linear EDR values or the export encoding, then
///   `displayStages`.
///
/// Conversions keep `EncodingConversion`'s stages except the identities (`.gamma(1)` transfers and exact
/// identity matrices), which change no value. Two encodings with the same primaries, white, transfer, range,
/// reference and reference white are one domain. Nothing is clipped beyond what each stage defines; the
/// caller's quantization clips. The plan carries alpha in lane 3 unchanged, so run it with `.straight` or
/// `.associatedEmissive` alpha (its stages are nonlinear).
public struct ColorPipeline: Sendable {
    /// `TransformPlan`'s stage limit, which the composed plan must respect.
    public static let maximumStages = 1024

    /// Where the pipeline's input comes from.
    public enum Source: Sendable {
        /// Straight code values in a camera or scene encoding, such as the catalog's camera log spaces
        /// (`camera.*`) or scene working spaces (`scene.*`). Log codes are the full-range normalized code
        /// values the curve's owner defines.
        case scene(RGBEncoding)
        /// A decoded video frame. The fused kernel's source fetch and `descriptor.signalStages()` run ahead
        /// of the plan; the plan starts from their straight R′G′B′, whose transfer and primaries `encoding`
        /// declares. `logCodes` says how a narrow-range log signal reaches a log curve.
        case video(VideoSourceDescriptor, encoding: RGBEncoding, logCodes: LogCodeMapping = .codeValues)
        /// A caller plan, run first, that returns three channels in `output`, such as `SceneBridge`'s ICC →
        /// scene-linear plan with its target encoding.
        case plan(TransformPlan, output: RGBEncoding)
    }


    /// How a narrow-range video signal reaches a log curve (`.log` or `.vLog` transfer). Camera log curves are
    /// defined on full-range normalized code values (code / (2^bits − 1)); the signal stages decode a
    /// narrow-range flag so that the black code maps to 0. Full-range sources and other transfers are
    /// unaffected.
    public enum LogCodeMapping: Hashable, Sendable {
        /// The curve receives the stored code / (2^bits − 1) whatever the range flag says, as the curves'
        /// owners define their code values: an affine stage after the signal stages undoes the narrow-range
        /// scaling (`VideoRangeTransform` at the descriptor's bit depth, luma pedestal and excursion).
        case codeValues
        /// The curve receives the range-decoded signal: black code at 0 and nominal white at 1. For files whose
        /// full-range log signal was rescaled into narrow range on the way.
        case rangeDecoded
    }

    /// One look slot: stages that take and return three channels in `encoding`. A nil encoding is the
    /// pipeline's grading space.
    public struct Look: Sendable {
        public let stages: [TransformStage]
        public let encoding: RGBEncoding?

        public init(stages: [TransformStage], in encoding: RGBEncoding?) {
            self.stages = stages
            self.encoding = encoding
        }

        /// An ASC CDL on straight RGB in `encoding`.
        public static func cdl(_ parameters: CDLParameters, in encoding: RGBEncoding? = nil) -> Look {
            Look(stages: [.cdl(parameters)], in: encoding)
        }

        /// A float shaper and cube whose input units are `encoding`'s code values.
        public static func lut(_ table: FloatLookupTable, in encoding: RGBEncoding) -> Look {
            Look(stages: [.floatLookup(table)], in: encoding)
        }

        /// A compiled `.cube` or CLF plan (`CubeLUT.transformPlan`, `CLFProcessList.transformPlan`) whose input
        /// is `encoding`'s code values.
        public static func lut(_ plan: TransformPlan, in encoding: RGBEncoding) -> Look {
            Look(stages: plan.stages, in: encoding)
        }

        /// A caller grade plan on straight RGB in `encoding`.
        public static func grade(_ plan: TransformPlan, in encoding: RGBEncoding? = nil) -> Look {
            Look(stages: plan.stages, in: encoding)
        }
    }

    /// The look slots, applied in this order: CDL, LUT, grade, then each grade operation in list order. Each
    /// operation runs in its own encoding (the grading space when nil), and the pipeline converts between them.
    ///
    /// The grade operations are `.primaryGrade`, `.liftGammaGain`, `.toneCurves`, `.hueCurves`, `.cdl` and
    /// `.qualifiedGrade` stages. Every stage's behavior version, and a qualified grade's qualifier and inner
    /// stages, must match the pipeline's. Hue curves and an OKLCh qualifier (at the top level or inside a
    /// qualified grade) need a zero-origin, relative linear encoding whose primaries and white are exactly their
    /// `OKLabPrimaries` (BT.709 or BT.2020 with D65), such as `linearRec2020`; an HSL qualifier, lift/gamma/gain
    /// and tone curves take any encoding; a primary grade takes the encoding it was built for. Build luma-weighted stages with `luminanceWeights(for:)` of the
    /// operation's encoding.
    public struct Looks: Sendable {
        public var cdl: Look?
        public var lut: Look?
        public var grade: Look?
        public var operations: [Look]

        public init(cdl: Look? = nil, lut: Look? = nil, grade: Look? = nil, operations: [Look] = []) {
            self.cdl = cdl
            self.lut = lut
            self.grade = grade
            self.operations = operations
        }
    }

    /// The scene-to-display rendering.
    public enum ViewTransform: Sendable {
        /// A forward ACES 2.0 Output Transform: linear AP0 in, display-linear RGB in `encoding.primaries` in
        /// cd/m² out. The display encoding must be the transform's own, which supplies `encodingStages`.
        case aces(ACESOutputTransform)
        /// Prism Filmic: scene-linear BT.2020 in, display-linear BT.2020 in cd/m² out, in [0, peak].
        case prismFilmic(PrismFilmic)
        /// The BT.2390 EETF for display-referred HDR: display-linear BT.2020 in cd/m² in and out.
        case bt2390(BT2390ToneMap)
        /// No view: the current domain continues to the display or export encoding.
        case bypass

        /// The forward Academy preset `preset`.
        public static func aces(
            _ preset: ACESOutputPreset, behavior: VideoBehaviorVersion = .v1
        ) throws(ColorPipelineError) -> ViewTransform {
            do throws(ACESOutputTransformError) {
                return .aces(try ACESOutputTransform.preset(preset, behavior: behavior))
            } catch {
                throw .invalidStage(.view, "\(error)")
            }
        }

        /// The nominal peak the view renders to, in cd/m², or nil for `.bypass`.
        var peak: Double? {
            switch self {
            case .aces(let t): t.peakLuminance
            case .prismFilmic(let f): f.peak
            case .bt2390(let m): m.targetPeak
            case .bypass: nil
            }
        }
    }

    /// Compression in target display-linear RGB, before the output transfer and range mapping.
    public enum DisplayGamutMapping: Hashable, Sendable {
        /// Derive BT.2020 compression for Prism Filmic or BT.2390 to Rec.709 or Display P3 (SDR or EDR).
        /// All other view and display combinations omit the stage.
        case automatic
        /// Omit the stage and use the direct conversion into the target encoding.
        case off
        /// Apply the caller's forward compression. An ACES view or scene-referred export rejects this option.
        case custom(GamutCompression)
    }

    /// The display or export encoding at the end of the pipeline.
    public enum Display: Sendable {
        /// ITU-R BT.709 primaries, D65, BT.1886 with zero black: V = (L / white)^(1/2.4), white in cd/m².
        case rec709BT1886(white: Double = 100)
        /// SMPTE P3 primaries with D65 and the IEC 61966-2-1 sRGB curve on L / white, white in cd/m². With an
        /// ACES view the preset's own sRGB-piecewise curve applies instead.
        case displayP3(white: Double = 100)
        /// ITU-R BT.2100 primaries with PQ on absolute cd/m². `peak` is the mastering peak in cd/m²; the view's
        /// peak must not exceed it, and nothing is clipped to it.
        case rec2100PQ(peak: Double)
        /// ITU-R BT.2100 primaries with HLG for a 1000 cd/m² display: the inverse BT.2100 OOTF (peak 1000 cd/m²,
        /// system gamma 1.2) and the HLG OETF, the same stages as the ACES HLG preset's encoding.
        case rec2100HLG
        /// Extended-linear Display P3 for EDR: display cd/m² / `sdrWhite`, so `sdrWhite` cd/m² is 1.0.
        case extendedLinearDisplayP3(sdrWhite: Double)
        /// Extended-linear Rec.2020 for EDR: display cd/m² / `sdrWhite`, so `sdrWhite` cd/m² is 1.0.
        case extendedLinearRec2020(sdrWhite: Double)
        /// Any encoding reachable from the current domain, for export (an ACES2065-1 or log intermediate after
        /// `.bypass`, or a display-referred file).
        case export(RGBEncoding)
    }

    /// The outputs of the ACES and wide-gamut presets.
    public enum PresetDisplay: Hashable, Sendable, CaseIterable {
        /// Rec.709 BT.1886, 100 cd/m².
        case rec709BT1886
        /// Extended-linear Display P3 with SDR white at `edrSDRWhite` cd/m², rendered for a 1000 cd/m² peak.
        case displayP3EDR
        /// Rec.2100 PQ mastered for 1000 cd/m².
        case rec2100PQ1000
    }

    public let source: Source
    public let workingSpace: RGBEncoding
    /// The encoding of look slots that state none.
    public let gradingSpace: RGBEncoding
    public let gamutCompression: GamutCompression?
    public let looks: Looks
    public let view: ViewTransform
    public let display: Display
    /// The selected policy. An automatic policy can resolve to zero or one stage in `plan`.
    public let displayGamutMapping: DisplayGamutMapping
    /// Caller stages after the display encoding, on its output (for example the Apple `1-1-1` preview plan's
    /// stages after `.rec709BT1886`).
    public let displayStages: [TransformStage]
    public let behavior: VideoBehaviorVersion
    /// The compiled pipeline. Its input is the source's (three channels except for a source plan).
    public let plan: TransformPlan

    /// The frame descriptor of a `.video` source, for `FusedVideoKernel` and `UberKernel`.
    public var videoSource: VideoSourceDescriptor? {
        if case .video(let descriptor, _, _) = source { return descriptor }
        return nil
    }

    /// Validates every slot, then composes and compiles the plan. Throws `ColorPipelineError`: slot checks
    /// before any stage is built, the stage limit and stage diagnostics while composing.
    public init(
        source: Source, workingSpace: RGBEncoding, gradingSpace: RGBEncoding? = nil,
        gamutCompression: GamutCompression? = nil, looks: Looks = Looks(), view: ViewTransform,
        display: Display, displayGamutMapping: DisplayGamutMapping = .automatic,
        displayStages: [TransformStage] = [], behavior: VideoBehaviorVersion = .v1
    ) throws(ColorPipelineError) {
        let grading = gradingSpace ?? workingSpace
        let route = try Self.route(
            source: source, workingSpace: workingSpace, gradingSpace: grading, gamutCompression: gamutCompression,
            looks: looks, view: view, display: display, displayGamutMapping: displayGamutMapping,
            displayStages: displayStages, behavior: behavior)
        var stages = [TransformStage]()
        for step in route.steps {
            switch step {
            case .stages(let s): stages += s
            case .convert(let from, let to, let slot, let mapping):
                stages += try Self.conversion(from: from, to: to, slot: slot, gamutMapping: mapping)
            }
        }
        guard stages.count <= Self.maximumStages else {
            throw .planTooLong(stages: stages.count, limit: Self.maximumStages)
        }
        do {
            plan = try TransformPlan(inputs: route.inputs, stages: stages)
        } catch {
            throw .invalidStage(.display, Self.message(error))
        }
        self.source = source
        self.workingSpace = workingSpace
        self.gradingSpace = grading
        self.gamutCompression = gamutCompression
        self.looks = looks
        self.view = view
        self.display = display
        self.displayGamutMapping = displayGamutMapping
        self.displayStages = displayStages
        self.behavior = behavior
    }

    // MARK: - Presets

    /// The ACES workflow: ACEScg working space, ACEScct for looks that state no encoding, optional Reference
    /// Gamut Compression (on by default), and the ACES 2.0 Output Transform:
    /// `Rec709-D65_100nit_in_Rec709-D65_BT1886` for `.rec709BT1886`, and `P3-D65_1000nit_in_Rec2100-D65_ST2084`
    /// for `.rec2100PQ1000` and for `.displayP3EDR`, whose Rec.2100 display light is converted to extended-linear
    /// Display P3 with SDR white at `edrSDRWhite(behavior:)`.
    public static func aces(
        source: Source, display: PresetDisplay, gamutCompression: Bool = true, looks: Looks = Looks(),
        displayStages: [TransformStage] = [], behavior: VideoBehaviorVersion = .v1
    ) throws(ColorPipelineError) -> ColorPipeline {
        let preset: ACESOutputPreset
        let output: Display
        switch display {
        case .rec709BT1886:
            preset = .rec709D65_100nit_in_Rec709D65_BT1886
            output = .rec709BT1886()
        case .displayP3EDR:
            preset = .p3D65_1000nit_in_Rec2100D65_ST2084
            output = .extendedLinearDisplayP3(sdrWhite: edrSDRWhite(behavior: behavior))
        case .rec2100PQ1000:
            preset = .p3D65_1000nit_in_Rec2100D65_ST2084
            output = .rec2100PQ(peak: 1000)
        }
        return try ColorPipeline(
            source: source, workingSpace: acesCG, gradingSpace: acesCCT,
            gamutCompression: gamutCompression ? .reference(behavior: behavior) : nil, looks: looks,
            view: .aces(preset, behavior: behavior), display: output, displayStages: displayStages,
            behavior: behavior)
    }

    /// The wide-gamut workflow: a D65 working space (linear Rec.2020 by default; pass the catalog's
    /// `scene.davinci-wg` or `scene.davinci-wg-intermediate` for DaVinci Wide Gamut), looks in `gradingSpace`
    /// (the working space by default), and Prism Filmic: `PrismFilmic.sdr()` for `.rec709BT1886` and
    /// `PrismFilmic.hdr(peak: 1000)` for `.rec2100PQ1000` and `.displayP3EDR`. Display gamut mapping is
    /// automatic for Rec.709 and P3. P3 EDR uses SDR white at `edrSDRWhite(behavior:)`.
    public static func wideGamut(
        source: Source, display: PresetDisplay, workingSpace: RGBEncoding = linearRec2020,
        gradingSpace: RGBEncoding? = nil, looks: Looks = Looks(), displayGamutMapping: DisplayGamutMapping = .automatic,
        displayStages: [TransformStage] = [],
        behavior: VideoBehaviorVersion = .v1
    ) throws(ColorPipelineError) -> ColorPipeline {
        let filmic: PrismFilmic
        let output: Display
        do {
            switch display {
            case .rec709BT1886:
                filmic = PrismFilmic.sdr(behavior: behavior)
                output = .rec709BT1886()
            case .displayP3EDR:
                filmic = try PrismFilmic.hdr(peak: 1000, behavior: behavior)
                output = .extendedLinearDisplayP3(sdrWhite: edrSDRWhite(behavior: behavior))
            case .rec2100PQ1000:
                filmic = try PrismFilmic.hdr(peak: 1000, behavior: behavior)
                output = .rec2100PQ(peak: 1000)
            }
        } catch {
            throw .invalidStage(.view, message(error))
        }
        return try ColorPipeline(
            source: source, workingSpace: workingSpace, gradingSpace: gradingSpace, looks: looks,
            view: .prismFilmic(filmic), display: output, displayGamutMapping: displayGamutMapping,
            displayStages: displayStages, behavior: behavior)
    }

    /// The display luminance the presets' EDR outputs place at 1.0: Report ITU-R BT.2408 HDR Reference White,
    /// 203 cd/m² (`BT2408.graphicsWhite`), the level where SDR white sits on an HDR display, so SDR graphics at
    /// 1.0 match the PQ output.
    public static func edrSDRWhite(behavior: VideoBehaviorVersion = .v1) -> Double {
        BT2408.graphicsWhite(behavior: behavior)
    }

    // MARK: - Grading luminance weights

    /// The luma weights of `encoding`: the luminance row of its normalized primary matrix
    /// (`LiftGammaGain.luminanceWeights(_:)`), which depends on the primaries and white alone. AP1 (ACEScg,
    /// ACEScct) gives (0.2722287, 0.6740818, 0.0536895).
    ///
    /// `LiftGammaGain.Mode.luminancePreserving`, `ToneCurves` luma and `ZoneMasks` default to BT.709 weights, and
    /// the pipeline never rewrites a stage the caller built. For a look in another encoding (ACEScct, ACEScg,
    /// DaVinci Wide Gamut, linear Rec.2020), pass these weights when building those stages. `PrimaryGrade`
    /// already defaults to its own encoding's luminance row. Imaginary primaries can give a
    /// negative weight (DaVinci Wide Gamut: 0.2741185, 0.8736319, −0.1477504); `PrimaryGrade` and `ZoneMasks`
    /// take it, while the wheels and tone curves need nonnegative weights and throw.
    public static func luminanceWeights(for encoding: RGBEncoding) -> SIMD3<Double> {
        LiftGammaGain.luminanceWeights(encoding)
    }

    // MARK: - Encodings the pipeline uses

    /// ACES2065-1: AP0 primaries, ACES white, linear relative scene light, CAT02 (the catalog's
    /// `scene.aces2065-1`). The ACES 2.0 view's input.
    public static let aces2065_1 = sceneEncoding(ACESPrimaries.ap0, transfer: .gamma(1), adaptation: .cat02)
    /// ACEScg: AP1 primaries, ACES white, linear relative scene light, CAT02 (the catalog's `scene.acescg`).
    /// Reference Gamut Compression's domain and the ACES preset's working space.
    public static let acesCG = sceneEncoding(ACESPrimaries.ap1, transfer: .gamma(1), adaptation: .cat02)
    /// ACEScct: AP1 primaries, ACES white, the ACEScct curve, CAT02 (the catalog's `scene.acescct`). The ACES
    /// preset's grading space.
    public static let acesCCT = sceneEncoding(ACESPrimaries.ap1, transfer: .log(.acesCCT), adaptation: .cat02)
    /// Linear Rec.2020: ITU-R BT.2020 primaries, D65, linear relative scene light (the catalog's
    /// `scene.rec2020-linear`). Prism Filmic's input and the wide-gamut preset's default working space.
    public static let linearRec2020 = sceneEncoding(ACESPresetPrimaries.rec2100, transfer: .gamma(1))

    private static func sceneEncoding(
        _ p: ACESPrimaries, transfer: TransferFunction, adaptation: ChromaticAdaptation = .bradford
    ) -> RGBEncoding {
        rgb(p, GrayEncodingParameters(transfer: transfer, reference: .scene, white: .relative(1)), adaptation)
    }

    /// Display-linear RGB in `p` in absolute cd/m².
    private static func displayLinear(_ p: ACESPrimaries, unit: Double = 1) -> RGBEncoding {
        rgb(p, GrayEncodingParameters(transfer: .gamma(1), reference: .display, white: .candelasPerSquareMetre(unit)))
    }

    private struct GrayEncodingParameters {
        let transfer: TransferFunction
        let reference: LightReference
        let white: ReferenceWhite
    }

    private static func rgb(
        _ p: ACESPrimaries, _ t: GrayEncodingParameters, _ adaptation: ChromaticAdaptation = .bradford
    ) -> RGBEncoding {
        // Published primaries and whites with finite, positive references: construction cannot fail.
        do {
            let tone = try GrayEncoding(white: p.white, transfer: t.transfer, reference: t.reference, referenceWhite: t.white)
            return try RGBEncoding(red: p.red, green: p.green, blue: p.blue, tone: tone, adaptation: adaptation)
        } catch { preconditionFailure("Pipeline encoding constants are invalid.") }
    }

    // MARK: - Routing

    private enum Step {
        case stages([TransformStage])
        case convert(RGBEncoding, RGBEncoding, ColorPipelineSlot, gamutMapping: GamutCompression?)
    }

    private struct Route {
        var inputs = 3
        var steps: [Step] = []
        var current: RGBEncoding

        mutating func enter(
            _ target: RGBEncoding, _ slot: ColorPipelineSlot, gamutMapping: GamutCompression? = nil
        ) throws(ColorPipelineError) {
            if ColorPipeline.sameDomain(current, target) {
                guard let gamutMapping else { return }
                if target.tone.transfer == .gamma(1), target.tone.range == 0...1 {
                    append([.gamutCompress(gamutMapping)])
                    return
                }
            }
            guard ColorPipeline.convertible(current, target) else { throw .incompatibleEncodings(slot) }
            steps.append(.convert(current, target, slot, gamutMapping: gamutMapping))
            current = target
        }

        mutating func append(_ stages: [TransformStage]) {
            if !stages.isEmpty { steps.append(.stages(stages)) }
        }
    }

    /// Validates the slots and lists the conversions and stages in order, without building any stage.
    private static func route(
        source: Source, workingSpace: RGBEncoding, gradingSpace: RGBEncoding, gamutCompression: GamutCompression?,
        looks: Looks, view: ViewTransform, display: Display, displayGamutMapping: DisplayGamutMapping,
        displayStages: [TransformStage],
        behavior: VideoBehaviorVersion
    ) throws(ColorPipelineError) -> Route {
        // Source.
        var route: Route
        let sourceEncoding: RGBEncoding
        switch source {
        case .scene(let encoding):
            sourceEncoding = encoding
            route = Route(current: encoding)
        case .video(let descriptor, let encoding, let mapping):
            sourceEncoding = encoding
            route = Route(current: encoding)
            route.append(try videoStages(descriptor, encoding: encoding, mapping: mapping, behavior: behavior))
        case .plan(let plan, let output):
            guard plan.outputs == 3 else { throw .slotWidth(.source, inputs: plan.inputs, outputs: plan.outputs) }
            try checkBehavior(plan.stages, .source, behavior)
            sourceEncoding = output
            route = Route(inputs: plan.inputs, current: output)
            route.append(plan.stages)
        }
        let hdrSource = sourceEncoding.tone.transfer == .pq || sourceEncoding.tone.transfer == .hlg
        try route.enter(workingSpace, .source)

        // Reference Gamut Compression on linear ACEScg.
        if let gamutCompression {
            guard gamutCompression.behavior == behavior else { throw .behaviorMismatch(.gamutCompression) }
            try route.enter(acesCG, .gamutCompression)
            route.append([.gamutCompress(gamutCompression)])
        }

        // Looks, in slot order.
        let slots = [(ColorPipelineSlot.cdl, looks.cdl), (.lut, looks.lut), (.grade, looks.grade)]
            + looks.operations.map { (ColorPipelineSlot.grade, Optional($0)) }
        for (slot, look) in slots {
            guard let look else { continue }
            try checkWidth(look.stages, slot, outputs: 3...3)
            try checkBehavior(look.stages, slot, behavior)
            try checkGradingEncoding(look.stages, in: look.encoding ?? gradingSpace, slot)
            try route.enter(look.encoding ?? gradingSpace, slot)
            route.append(look.stages)
        }

        // View.
        switch view {
        case .aces(let t):
            guard t.behavior == behavior else { throw .behaviorMismatch(.view) }
            guard !t.inverse else { throw .invalidStage(.view, "The ACES 2.0 view must be a forward Output Transform.") }
            try route.enter(aces2065_1, .view)
            route.append([.aces2Output(t)])
            route.current = displayLinear(t.encoding.primaries)
        case .prismFilmic(let f):
            guard f.behavior == behavior else { throw .behaviorMismatch(.view) }
            try route.enter(linearRec2020, .view)
            route.append([.filmicView(f)])
            route.current = displayLinear(ACESPresetPrimaries.rec2100)
        case .bt2390(let m):
            guard m.behavior == behavior else { throw .behaviorMismatch(.view) }
            try route.enter(displayLinear(ACESPresetPrimaries.rec2100), .view)
            route.append([.bt2390ToneMap(m)])
        case .bypass:
            break
        }

        // Display or export encoding.
        try routeDisplay(display, view: view, hdrSource: hdrSource, gamutMapping: displayGamutMapping,
                         behavior: behavior, route: &route)
        try checkWidth(displayStages, .display, outputs: 3...4)
        try checkBehavior(displayStages, .display, behavior)
        route.append(displayStages)
        return route
    }

    private static func routeDisplay(
        _ display: Display, view: ViewTransform, hdrSource: Bool, gamutMapping: DisplayGamutMapping,
        behavior: VideoBehaviorVersion, route: inout Route
    ) throws(ColorPipelineError) {
        let sceneReferred = route.current.tone.reference == .scene
        let bypass: Bool = if case .bypass = view { true } else { false }
        if case .custom(let mapping) = gamutMapping {
            guard mapping.behavior == behavior else { throw .behaviorMismatch(.displayGamutMapping) }
            guard !mapping.inverse else {
                throw .invalidStage(.displayGamutMapping, "Display gamut mapping requires forward compression.")
            }
            if case .aces = view {
                throw .invalidStage(.displayGamutMapping, "The ACES view includes its own display gamut mapping.")
            }
        }
        func positive(_ value: Double, _ name: String) throws(ColorPipelineError) {
            guard value.isFinite, value > 0 else { throw .invalidDisplay("\(name) must be finite and positive.") }
        }
        func fits(_ displayPeak: Double) throws(ColorPipelineError) {
            if let peak = view.peak, peak > displayPeak {
                throw .viewPeakExceedsDisplay(viewPeak: peak, displayPeak: displayPeak)
            }
        }
        func needsView(sdr: Bool) throws(ColorPipelineError) {
            if bypass, sceneReferred || (sdr && hdrSource) { throw .missingViewTransform }
        }
        // An ACES view supplies its own display encoding; the selected display must be that encoding.
        func acesEncoding(_ expected: ACESDisplayEncoding, white: Double? = nil) throws(ColorPipelineError) -> Bool {
            guard case .aces(let t) = view else { return false }
            guard t.encoding == expected, white == nil || white == ACESDisplayEncoding.relativeWhite else {
                throw .acesEncodingMismatch(t.encoding)
            }
            route.append(t.encoding.encodingStages)
            return true
        }
        let rec2100 = ACESPresetPrimaries.rec2100
        let rendersBT2020: Bool = switch view {
        case .prismFilmic, .bt2390: true
        case .aces, .bypass: false
        }
        func enterDisplay(_ target: RGBEncoding, automaticTarget: ACESPrimaries? = nil) throws(ColorPipelineError) {
            let mapping: GamutCompression?
            switch gamutMapping {
            case .automatic:
                if rendersBT2020, let automaticTarget {
                    do {
                        mapping = try GamutCompression.displayMapping(
                            from: displayLinear(rec2100), to: displayLinear(automaticTarget), behavior: behavior)
                    } catch {
                        throw .invalidStage(.displayGamutMapping, message(error))
                    }
                } else {
                    mapping = nil
                }
            case .off:
                mapping = nil
            case .custom(let custom):
                guard target.tone.reference == .display else { throw .incompatibleEncodings(.displayGamutMapping) }
                mapping = custom
            }
            try route.enter(target, .display, gamutMapping: mapping)
        }
        switch display {
        case .rec709BT1886(let white):
            try positive(white, "The SDR white")
            try needsView(sdr: true)
            guard try !acesEncoding(ACESDisplayEncoding(primaries: ACESPresetPrimaries.rec709, transfer: .bt1886), white: white)
            else { return }
            try fits(white)
            let p = ACESPresetPrimaries.rec709
            try enterDisplay(rgb(p, .init(transfer: .gamma(2.4), reference: .display,
                                          white: .candelasPerSquareMetre(white))), automaticTarget: p)
        case .displayP3(let white):
            try positive(white, "The SDR white")
            try needsView(sdr: true)
            guard try !acesEncoding(ACESDisplayEncoding(primaries: ACESPresetPrimaries.p3, transfer: .sRGBPiecewise), white: white)
            else { return }
            try fits(white)
            let p = ACESPresetPrimaries.p3
            try enterDisplay(rgb(p, .init(transfer: .sRGB, reference: .display,
                                          white: .candelasPerSquareMetre(white))), automaticTarget: p)
        case .rec2100PQ(let peak):
            try positive(peak, "The PQ peak")
            guard peak <= 10000 else { throw .invalidDisplay("The PQ peak must be at most 10 000 cd/m².") }
            try needsView(sdr: false)
            try fits(peak)
            guard try !acesEncoding(ACESDisplayEncoding(primaries: rec2100, transfer: .pq)) else { return }
            try enterDisplay(rgb(rec2100, .init(transfer: .pq, reference: .display, white: .candelasPerSquareMetre(peak))))
        case .rec2100HLG:
            try needsView(sdr: false)
            let hlg = ACESDisplayEncoding(primaries: rec2100, transfer: .hlg)
            try fits(ACESDisplayEncoding.hlgPeak)
            guard try !acesEncoding(hlg) else { return }
            try enterDisplay(displayLinear(rec2100))
            route.append(hlg.encodingStages)
        case .extendedLinearDisplayP3(let white):
            try positive(white, "The EDR SDR white")
            try needsView(sdr: false)
            let p = ACESPresetPrimaries.p3
            try enterDisplay(displayLinear(p, unit: white), automaticTarget: p)
        case .extendedLinearRec2020(let white):
            try positive(white, "The EDR SDR white")
            try needsView(sdr: false)
            try enterDisplay(displayLinear(rec2100, unit: white))
        case .export(let encoding):
            if bypass, sceneReferred, encoding.tone.reference == .display { throw .missingViewTransform }
            try enterDisplay(encoding)
        }
    }

    /// The stages a `.video` source adds after the signal stages: for a narrow-range signal reaching a log
    /// curve with `.codeValues`, the affine map from range-decoded R′G′B′ to code / (2^bits − 1).
    private static func videoStages(
        _ descriptor: VideoSourceDescriptor, encoding: RGBEncoding, mapping: LogCodeMapping,
        behavior: VideoBehaviorVersion
    ) throws(ColorPipelineError) -> [TransformStage] {
        do {
            _ = try descriptor.signalStages(behavior: behavior)
        } catch {
            throw .videoSource(message(error))
        }
        let tagged = descriptor.signal.transfer
        let declared = encoding.tone.transfer
        for (code, transfer) in [(CICPTransferCharacteristics.pq, TransferFunction.pq), (.hlg, .hlg)]
        where tagged == code && declared != transfer {
            throw .videoSource("The signal's CICP transfer \(code.rawValue) contradicts the declared encoding.")
        }
        let log: Bool = switch declared {
        case .log, .vLog: true
        default: false
        }
        guard log, descriptor.signal.range == .narrow, mapping == .codeValues else { return [] }
        let bits: Int
        switch descriptor.packing {
        case .native(let b), .msbPacked(let b): bits = b
        case .normalizedFloat: return []  // Float samples are always full range.
        }
        do {
            // The narrow-range luma pedestal and excursion at the code depth, as VideoRangeTransform stores them.
            let range = try VideoRangeTransform(range: .narrow, packing: .native(bits: bits), behavior: behavior)
            let black = range.encode(.zero).x
            let scale = Float(range.encode(SIMD3(1, 0, 0)).x - black)
            let offset = Float(black)
            return [.matrix(SIMD4(scale, 0, 0, offset), SIMD4(0, scale, 0, offset), SIMD4(0, 0, scale, offset))]
        } catch {
            throw .videoSource(message(error))
        }
    }

    // MARK: - Building

    /// `EncodingConversion`'s plan stages without its identities.
    private static func conversion(
        from source: RGBEncoding, to destination: RGBEncoding, slot: ColorPipelineSlot,
        gamutMapping: GamutCompression?
    ) throws(ColorPipelineError) -> [TransformStage] {
        do {
            var stages = try EncodingConversion(from: source, to: destination).transformPlan().stages
            if let gamutMapping {
                // EncodingConversion puts the linear matrix immediately before the first output transfer.
                guard let boundary = stages.firstIndex(where: {
                    if case .transfer(_, _, true) = $0 { return true }
                    return false
                }) else {
                    throw ColorError("The display conversion has no output transfer.")
                }
                stages.insert(.gamutCompress(gamutMapping), at: boundary)
            }
            return stages.filter { !isIdentity($0) }
        } catch {
            throw .invalidStage(slot, message(error))
        }
    }

    private static func isIdentity(_ stage: TransformStage) -> Bool {
        switch stage {
        case .transfer(_, .gamma(let g), _): return g == 1
        case .matrix(let a, let b, let c): return a == SIMD4(1, 0, 0, 0) && b == SIMD4(0, 1, 0, 0) && c == SIMD4(0, 0, 1, 0)
        default: return false
        }
    }

    /// Whether `EncodingConversion` can join the two encodings.
    private static func convertible(_ a: RGBEncoding, _ b: RGBEncoding) -> Bool {
        a.tone.reference == b.tone.reference && a.tone.referenceWhite.absolute == b.tone.referenceWhite.absolute
    }

    private static func sameDomain(_ a: RGBEncoding, _ b: RGBEncoding) -> Bool {
        a.red == b.red && a.green == b.green && a.blue == b.blue && a.tone.white == b.tone.white
            && a.tone.transfer == b.tone.transfer && a.tone.range == b.tone.range
            && a.tone.reference == b.tone.reference && a.tone.referenceWhite == b.tone.referenceWhite
    }

    private static func checkWidth(
        _ stages: [TransformStage], _ slot: ColorPipelineSlot, outputs: ClosedRange<Int>
    ) throws(ColorPipelineError) {
        guard !stages.isEmpty else { return }
        let plan: TransformPlan
        do {
            plan = try TransformPlan(inputs: 3, stages: stages)
        } catch {
            throw .invalidStage(slot, message(error))
        }
        guard outputs.contains(plan.outputs) else { throw .slotWidth(slot, inputs: 3, outputs: plan.outputs) }
    }

    private static func checkBehavior(
        _ stages: [TransformStage], _ slot: ColorPipelineSlot, _ behavior: VideoBehaviorVersion
    ) throws(ColorPipelineError) {
        for stage in stages where behaviorVersions(of: stage).contains(where: { $0 != behavior }) {
            throw .behaviorMismatch(slot)
        }
    }

    /// The behavior versions a stage carries: its own, and for a qualified grade the qualifier's and every
    /// inner stage's. Stages without a behavior version (conversions, transfers, LUTs) carry none.
    package static func behaviorVersions(of stage: TransformStage) -> [VideoBehaviorVersion] {
        switch stage {
        case .gamutCompress(let s): [s.behavior]
        case .aces2Output(let s): [s.behavior]
        case .bt2390ToneMap(let s): [s.behavior]
        case .filmicView(let s): [s.behavior]
        case .cdl(let s): [s.behavior]
        case .clfLog(let s): [s.behavior]
        case .clfExponent(let s): [s.behavior]
        case .primaryGrade(let s): [s.behavior]
        case .liftGammaGain(let s): [s.behavior]
        case .toneCurves(let s): [s.behavior]
        case .hueCurves(let s): [s.behavior]
        case .chromaKey(let s): [s.behavior]
        case .spillSuppress(let s): [s.behavior]
        case .broadcastLegalize(let s): [s.behavior]
        case .qualifiedGrade(let s): [s.qualifier.behavior] + s.stages.flatMap(behaviorVersions(of:))
        default: []
        }
    }

    /// Checks that the grading stages of a look run in an encoding they support. Hue curves and an OKLCh
    /// qualifier, at the top level or inside a qualified grade, take zero-origin linear RGB with a relative
    /// reference white whose primaries and white are exactly their `OKLabPrimaries`: ITU-R BT.709 or BT.2020
    /// chromaticities with the D65 white. A primary grade, at either level, takes the encoding it was built for.
    private static func checkGradingEncoding(
        _ stages: [TransformStage], in encoding: RGBEncoding, _ slot: ColorPipelineSlot
    ) throws(ColorPipelineError) {
        for primaries in stages.flatMap(okLabPrimaries(of:)) where !supports(encoding, primaries) {
            throw .incompatibleEncodings(slot)
        }
        for grade in stages.flatMap(primaryGrades(in:)) where !sameDomain(grade.encoding, encoding) {
            throw .incompatibleEncodings(slot)
        }
    }

    /// The primary grades in `stage`, including a qualified grade's inner ones.
    private static func primaryGrades(in stage: TransformStage) -> [PrimaryGrade] {
        switch stage {
        case .primaryGrade(let s): [s]
        case .qualifiedGrade(let s): s.stages.flatMap(primaryGrades(in:))
        default: []
        }
    }

    /// The `OKLabPrimaries` each OKLab stage in `stage` assumes of its input.
    private static func okLabPrimaries(of stage: TransformStage) -> [OKLabPrimaries] {
        switch stage {
        case .hueCurves(let s):
            return [s.primaries]
        case .qualifiedGrade(let s):
            var primaries = [OKLabPrimaries]()
            if case .oklch(let p) = s.qualifier.space { primaries.append(p) }
            return primaries + s.stages.flatMap(okLabPrimaries(of:))
        default:
            return []
        }
    }

    /// Whether `encoding` is the zero-origin, relative linear RGB that an OKLab stage on `primaries` takes.
    private static func supports(_ encoding: RGBEncoding, _ primaries: OKLabPrimaries) -> Bool {
        let expected = switch primaries {
        case .rec709: ACESPresetPrimaries.rec709
        case .rec2020: ACESPresetPrimaries.rec2100
        }
        return encoding.tone.transfer == .gamma(1) && encoding.tone.range.lowerBound == 0
            && !encoding.tone.referenceWhite.absolute && encoding.tone.white == expected.white
            && encoding.red == expected.red && encoding.green == expected.green && encoding.blue == expected.blue
    }

    private static func message(_ error: any Error) -> String {
        (error as? ColorError)?.message ?? String(describing: error)
    }
}

extension ColorPipeline.Source {
    /// A decoded video frame whose encoding is the one its CICP description maps to
    /// (`VideoSignalDescription.rgbEncoding(behavior:)`). Throws `.videoSource` when the engine does not model the
    /// description's code points; declare the encoding with `.video(_:encoding:logCodes:)` instead.
    public static func video(
        _ descriptor: VideoSourceDescriptor, logCodes: ColorPipeline.LogCodeMapping = .codeValues,
        behavior: VideoBehaviorVersion = .v1
    ) throws(ColorPipelineError) -> Self {
        guard let encoding = descriptor.signal.rgbEncoding(behavior: behavior) else {
            throw .videoSource("The engine has no encoding for this video signal's CICP code points.")
        }
        return .video(descriptor, encoding: encoding, logCodes: logCodes)
    }
}
