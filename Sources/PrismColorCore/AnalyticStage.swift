import Foundation

/// A three-channel plan stage whose math lives in Core: its parameters, its CPU `Double` reference and its
/// Metal statements come from one definition, so every backend runs the same equations. The stages
/// `TransformStage.gamutCompress`, `.aces2Output`, `.bt2390ToneMap`, `.filmicView`, `.floatLookup`, `.cdl`,
/// `.clfLog`, `.clfExponent`, `.primaryGrade`, `.liftGammaGain`, `.toneCurves`, `.hueCurves`, `.qualifiedGrade`,
/// `.chromaKey`, `.spillSuppress` and `.broadcastLegalize` carry a conforming value.
package protocol AnalyticStage: Sendable {
    /// Throws when the parameters cannot run. `TransformPlan` calls it for every such stage.
    func validate() throws
    /// The CPU `Double` reference on straight RGB.
    func evaluate(_ rgb: SIMD3<Double>) -> SIMD3<Double>
    /// Metal statements that replace `v.xyz`. Host data the statements read goes in `coefficients`, which
    /// the emitter appends to the `curves` buffer starting at index `base`.
    func metalStatements(base: Int) throws -> (source: String, coefficients: [Float])
}

/// An analytic stage that can produce a matte, such as a keyer or a qualifier that exports its matte.
/// `matte(_:)` takes the same input as `evaluate(_:)`; a non-nil value replaces lane 3 of the plan's sample, and
/// the stage's Metal statements then write `v.w` themselves. Nil leaves lane 3 unchanged. Video kernels combine
/// lane 3 with the source alpha as their matte output mode says.
package protocol MatteStage: AnalyticStage {
    /// The CPU `Double` matte for straight RGB, nominally in [0, 1], or nil when the stage writes no matte.
    func matte(_ rgb: SIMD3<Double>) -> Double?
}

/// The error a stage type throws until its definition is implemented.
func unimplementedStage(_ name: String) -> ColorError {
    ColorError("The \(name) stage is not implemented.", reason: .unsupportedConversion)
}
