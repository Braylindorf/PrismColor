import Foundation

/// Published camera and grading log encodings. Each case follows its owner's document; see `docs/video.md`.
///
/// The encoded value is the full-range normalized signal the document defines (a code value divided by
/// `2^bits − 1`); narrow-range mapping belongs to the signal stages. The linear value is scene-linear light
/// as the document defines it, with 0.18 at mid gray unless `docs/video.md` states otherwise. Neither side is
/// clamped: values below black and above white follow the curve's own extension.
public enum LogCurve: Hashable, Sendable {
    // Cinema (`LogCurvesCinema.swift`)
    case sLog3
    case logC3(LogC3ExposureIndex)
    case logC4
    case acesCCT
    case davinciIntermediate
    // Broadcast and mirrorless (`LogCurvesBroadcast.swift`)
    case log3G10
    case canonLog2
    case canonLog3
    case blackmagicFilmGen5
    case fLog
    case fLog2
    case nLog
    case dLog

    /// Code value to scene-linear light.
    public func decode(_ x: Double, behavior: VideoBehaviorVersion = .v1) -> Double {
        evaluate(x, inverse: false, behavior: behavior)
    }
    /// Scene-linear light to code value.
    public func encode(_ x: Double, behavior: VideoBehaviorVersion = .v1) -> Double {
        evaluate(x, inverse: true, behavior: behavior)
    }
    public func decode(_ values: [Float], behavior: VideoBehaviorVersion = .v1) -> [Float] {
        values.map { evaluate($0, inverse: false, behavior: behavior) }
    }
    public func encode(_ values: [Float], behavior: VideoBehaviorVersion = .v1) -> [Float] {
        values.map { evaluate($0, inverse: true, behavior: behavior) }
    }

    /// An expression over a caller-supplied scalar Metal float, from the same equations as CPU evaluation.
    public func metalExpression(input: String, encoding: Bool, behavior: VideoBehaviorVersion = .v1) -> String {
        evaluate(ShaderScalar(input), inverse: encoding, behavior: behavior).source
    }

    /// `inverse` encodes (linear → code), matching `TransferFunction`.
    func evaluate<S: CurveScalar>(_ x: S, inverse: Bool, behavior: VideoBehaviorVersion) -> S {
        switch self {
        case .sLog3, .logC3, .logC4, .acesCCT, .davinciIntermediate:
            return evaluateCinema(x, inverse: inverse, behavior: behavior)
        case .log3G10, .canonLog2, .canonLog3, .blackmagicFilmGen5, .fLog, .fLog2, .nLog, .dLog:
            return evaluateBroadcast(x, inverse: inverse, behavior: behavior)
        }
    }
}
