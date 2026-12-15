@preconcurrency import ColorSync
import Foundation
import PrismColorCore

/// Imports straight, ICC-tagged device color into relative scene-linear RGB with diffuse white at 1.
/// The ICC leg ends at extended linear Display P3 and owns media-white scaling, perceptual black
/// adjustment and black point compensation. The final matrix changes primaries and adapts white;
/// it maps P3 unit white to working-space unit white, with zero offset and no clipping or luminance scaling.
public struct SceneBridge: Sendable {
    /// Number of leading device channels in a sample.
    public let inputChannels: Int
    /// Numerical behavior selected when the bridge is built.
    public let behavior: VideoBehaviorVersion

    private enum Implementation: Sendable {
        case qualified(ColorConversion, EncodingConversion, PlanInspection)
        case unsupported(ColorError)
    }

    private let implementation: Implementation

    private static let displayP3 = Result {
        // ColorSyncProfile.h declares the system Display P3 profile name.
        try AppleProfile.colorSyncNamed(kColorSyncDisplayP3Profile.takeUnretainedValue())
    }

    private static let linearP3 = Result {
        // Apple Display P3 Color Encoding, ICC registry (registry.color.org/rgb-registry/displayp3).
        try RGBEncoding(red: .init(0.68, 0.32), green: .init(0.265, 0.690), blue: .init(0.15, 0.06),
                        tone: GrayEncoding(white: .d65, transfer: .gamma(1), reference: .scene))
    }

    /// The rendering intents qualified against a direct ColorSync link for this behavior version.
    public static func enabledIntents(behavior: VideoBehaviorVersion = .v1) -> Set<RenderingIntent> {
        enabledIntents(policy: nil, behavior: behavior)
    }

    /// The qualified rendering intents for the requested ICC policy and behavior version.
    public static func enabledIntents(
        policy: ICCPolicy?, behavior: VideoBehaviorVersion = .v1
    ) -> Set<RenderingIntent> {
        switch (behavior, policy) {
        case (.v1, nil), (.v1, .prismV1), (.v2, nil), (.v2, .prismV1): [.perceptual, .relativeColorimetric, .saturation]
        case (.v1, .specification), (.v2, .specification): []
        }
    }

    /// The target must use unit gamma, full-range (0...1) nominal codes and relative scene light with
    /// diffuse white at 1. Its declared chromatic adaptation governs the analytic matrix.
    /// V1 qualifies linked ColorSync with a nil ICC policy and black point mode `.off` or
    /// `.colorSyncOption`, and the owned `.prismV1` route with `.off` or `.iso18619`.
    public init(
        from source: AppleProfile, to target: RGBEncoding, options: ConversionOptions = .init(),
        behavior: VideoBehaviorVersion = .v1
    ) throws {
        guard target.tone.reference == .scene, target.tone.transfer == .gamma(1),
              target.tone.range == 0...1, target.tone.referenceWhite == .relative(1)
        else {
            throw ColorError(
                "Expected full-range scene-linear RGB with relative diffuse white at 1.",
                reason: .unsupportedConversion)
        }
        inputChannels = source.channelCount
        self.behavior = behavior
        guard options.policy != .specification else {
            implementation = .unsupported(ColorError(
                "The specification ICC policy is unsupported in \(behavior).",
                reason: .unsupportedConversion))
            return
        }
        guard Self.enabledIntents(policy: options.policy, behavior: behavior).contains(options.intent) else {
            implementation = .unsupported(ColorError(
                "Rendering intent \(options.intent) is unsupported in \(behavior) because the ICC leg uses Display P3's media white.",
                reason: .unsupportedConversion))
            return
        }
        let compensatedMode: BlackPointMode = options.policy == nil ? .colorSyncOption : .iso18619
        guard options.blackPoint == .off || options.blackPoint == compensatedMode else {
            implementation = .unsupported(ColorError(
                "Black point mode \(options.blackPoint) is unsupported with the requested ICC policy in \(behavior). Use off or \(compensatedMode).",
                reason: .unsupportedConversion))
            return
        }

        let workingSpace = try EncodingConversion(from: Self.linearP3.get(), to: target)
        let analyticPlan = try workingSpace.transformPlan()
        guard let matrix = analyticPlan.stages.first(where: { if case .matrix = $0 { true } else { false } }) else {
            throw ColorError("Missing working-space matrix.", reason: .unsupportedConversion)
        }
        let icc = try ColorConversion.make(from: source, to: Self.displayP3.get(), options: options)
        if options.policy == .prismV1, case .colorSyncFallback(let reason) = icc.route {
            implementation = .unsupported(ColorError(
                "The scene bridge requires the owned ICC route: \(reason)",
                reason: .unsupportedConversion))
            return
        }
        let inspection: PlanInspection
        switch icc.inspectPlan(linearDisplayP3: true) {
        case .unsupported(let reason):
            inspection = .unsupported(reason)
        case .recognized(let p3):
            do {
                inspection = .recognized(try TransformPlan(inputs: p3.inputs, stages: p3.stages + [matrix]))
            } catch {
                inspection = .unsupported(error.localizedDescription)
            }
        }
        implementation = .qualified(icc, workingSpace, inspection)
    }

    /// Returns the ICC-to-P3 stages followed by one RGB matrix for use with packed Float SIMD4 samples.
    /// An unsupported inspection carries the option, intent or ICC stage diagnostic.
    /// The CPU reference remains available when the ICC leg exposes linear Display P3.
    public func inspectPlan() -> PlanInspection {
        switch implementation {
        case .qualified(_, _, let inspection): inspection
        case .unsupported(let error): .unsupported(error.message)
        }
    }

    /// Evaluates one straight device sample in the leading `inputChannels` lanes. RGB, gray and CMYK
    /// codes are nominally normalized to 0...1. Lab uses ColorSync's normalized representation
    /// (L/100, a/256 + 0.5, b/256 + 0.5) and XYZ is unscaled.
    /// Alpha travels separately. The linked ColorSync leg uses Float, and the final RGB conversion uses
    /// Double and retains signed and above-one values. Throws when the intent, options or ICC reference
    /// are unsupported.
    public func convert(_ sample: SIMD4<Double>) throws -> SIMD3<Double> {
        switch implementation {
        case .qualified(let icc, let workingSpace, _):
            return workingSpace.convert(try icc.linearDisplayP3(sample))
        case .unsupported(let error):
            throw error
        }
    }
}
