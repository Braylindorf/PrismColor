// Derived from the Academy Color Encoding System (ACES) 2.0 transforms in `aces-aswf/aces-core` and
// `aces-aswf/aces-output`, rewritten in Swift and Metal for PrismColor. See NOTICE.
// Copyright Contributors to the ACES Project.
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

// ACES 2.0 chroma compression and gamut compression, and the per-target tables they read.
//
// The Academy's ACES 2.0 Output Transform documentation (docs.acescentral.com, Output Transforms → Technical
// details → Chroma compression and Gamut compression) states the toe function, the chroma compression
// parameters, the compression vector, the boundary approximation, the smooth minimum and the reach-mode
// compression. Where it is silent (the focus lightness, the focus distance and the lower hull's peak
// dependence, and how every table is sampled and built), the Academy's Apache-2.0 CTL in `aces-aswf/aces-core`
// at `ACES2.referenceCommit` defines `VideoBehaviorVersion.v1`. The equations below are derived from both in
// this engine's own structure; a comment of the form "ACES 2.0 CTL, aces-core 069b0bc, lib/<file>, <function>"
// marks each value that only the CTL states. White limiting is a display-encoding step and is not part of
// this file.

/// An ACES 2.0 rendering target that cannot be built.
public enum ACESRenderingTargetError: Error, Hashable, Sendable {
    /// The peak or limiting primaries are rejected by the tone scale or the appearance model.
    case parameter(ACESParameterError)
    /// The limiting gamut's corners at the peak (red, yellow, green, cyan, blue, magenta) do not all have
    /// positive lightness and colorfulness and strictly increasing hues in that cyclic order, so the cusp
    /// path is not a function of hue and no hue table can be built from it.
    case limitingGamutHueOrder
}

// MARK: - Rendering target

/// One ACES 2.0 rendering target, a peak luminance and limiting primaries with their white (for example
/// 1000 cd/m² P3-D65), with everything the chroma compressor and gamut compressor derive from it.
///
/// Every operation works in the JMh of `inputModel` (AP0 in the Output Transform's viewing condition): J is
/// lightness (100 at the 100 cd/m² white), M colorfulness, h hue in degrees. J and M are meaningful for J ≥ 0
/// and M ≥ 0; any finite h is accepted, wrapped into [0, 360) for table lookups and returned unchanged.
/// The Output Transform runs, per pixel: AP0 clamped through AP1 to [0, `toneScale.forwardLimit`] →
/// `inputModel.jmh(fromRGB:)` → `toneMapAndCompressChroma` → `compressGamut` →
/// `limitingModel.rgb(fromJMh:)`, which gives linear RGB in the limiting primaries with 1 at 100 cd/m²;
/// white limiting and the display encoding follow. The inverse runs the same steps backwards.
///
/// Construction samples the limiting gamut and the AP1 reach gamut into tables of `tableEntryCount`
/// entries each (`tableSize` nominal entries plus one wrapped copy at each end): the hue coordinates, the
/// limiting gamut's cusp lightness and colorfulness at those hues, the reciprocal of the upper hull gamma at
/// those hues, and the reach colorfulness at `limitLightness` at every whole degree.
///
/// ACES 2.0 as defined by `ACES2.referenceCommit` (`VideoBehaviorVersion.v1`).
public struct ACESRenderingTarget: Hashable, Sendable {
    /// Display peak in cd/m², in `ACESToneScale.peakRange`.
    public let peakLuminance: Double
    /// The limiting primaries and white. Output is limited to their RGB cube scaled to the peak, and the
    /// white is the creative white the output's neutrals take.
    public let limitingPrimaries: ACESPrimaries
    public let behavior: VideoBehaviorVersion
    public let toneScale: ACESToneScale
    /// AP0 in the Output Transform's viewing condition: the space every JMh value here is expressed in.
    public let inputModel: ACESAppearanceModel
    /// AP1, the reach gamut: chroma and gamut compression map its boundary onto the limiting gamut's.
    public let reachModel: ACESAppearanceModel
    /// The limiting primaries in the Output Transform's viewing condition.
    public let limitingModel: ACESAppearanceModel
    /// The J of an achromatic color at `peakLuminance` (`J_max`).
    public let limitLightness: Double
    /// The J of an achromatic color at the tone scale's gray target, toward which the compression focus moves.
    public let midLightness: Double
    /// Chroma expansion strength: max(0.2, 1.3 − 1.3 · 0.69 · log₁₀(peak / 100)).
    public let saturation: Double
    /// Chroma expansion threshold near black: 0.5 / peak.
    public let saturationThreshold: Double
    /// Chroma compression strength: 2.4 + 2.4 · 3.3 · log₁₀(peak / 100).
    public let compression: Double
    /// The peak factor of the AP1 cusp fit that normalizes M: (0.03379 · peak)^0.30596 − 0.45135.
    public let chromaNormalizationScale: Double
    /// The focus distance, which scaled by `limitLightness` sets the compression vector's slope gain.
    public let focusDistance: Double
    /// The gamma of the lower gamut hull approximation.
    public let lowerHullGamma: Double
    let chroma: ACESChromaCompressionKernel<Double>
    let gamut: ACESGamutCompressionKernel<Double>
    let tables: ACESGamutTableKernel<Double>

    /// Nominal entries per table: one per degree of hue. ACES 2.0 CTL, aces-core 069b0bc,
    /// lib/Lib.Academy.OutputTransform.ctl, `tableSize`.
    public static let tableSize = 360
    /// Entries per table: `tableSize` plus a wrapped copy at each end (`additionalTableEntries`, ibid.).
    public static let tableEntryCount = tableSize + 2

    /// Every input and output J and M of the compression operations is clamped to
    /// ±`ACESAppearanceModel.magnitudeLimit`, so finite input gives finite output.
    public static let magnitudeLimit = ACESAppearanceModel.magnitudeLimit

    /// Throws when the peak is outside `ACESToneScale.peakRange` or not finite, when the limiting white
    /// cannot be adapted to, or when the limiting gamut's corners do not run around hue in order. The
    /// computed tables always have `tableEntryCount` entries.
    public init(peakLuminance: Double, limitingPrimaries: ACESPrimaries, behavior: VideoBehaviorVersion = .v1)
        throws(ACESRenderingTargetError)
    {
        let tone: ACESToneScale
        let input: ACESAppearanceModel
        let reach: ACESAppearanceModel
        let limiting: ACESAppearanceModel
        do throws(ACESParameterError) {
            tone = try ACESToneScale(peakLuminance: peakLuminance, behavior: behavior)
            input = try ACESAppearanceModel(primaries: .ap0, behavior: behavior)
            reach = try ACESAppearanceModel(primaries: .ap1, behavior: behavior)
            limiting = try ACESAppearanceModel(primaries: limitingPrimaries, behavior: behavior)
        } catch {
            throw .parameter(error)
        }
        self.peakLuminance = peakLuminance
        self.limitingPrimaries = limitingPrimaries
        self.behavior = behavior
        toneScale = tone
        inputModel = input
        reachModel = reach
        limitingModel = limiting
        switch behavior {
        case .v1, .v2:
            let logPeak = tone.logPeak
            let jMax = input.lightness(luminance: peakLuminance)
            let gammaInverse = 1 / input.lightnessExponent
            limitLightness = jMax
            // The chroma compression parameters are those of the documentation's Chroma compression section.
            saturation = max(0.2, 1.3 - 1.3 * 0.69 * logPeak)
            saturationThreshold = 0.5 / peakLuminance
            compression = 2.4 + 2.4 * 3.3 * logPeak
            chromaNormalizationScale = pow(0.03379 * peakLuminance, 0.30596) - 0.45135
            // ACES 2.0 CTL, aces-core 069b0bc, lib/Lib.Academy.OutputTransform.ctl, init_ODTParams: the mid
            // lightness is the J of the tone scale's gray target (`c_t`); the focus distance is 1.35 raised by
            // 1.75 of itself per decade of peak (`focus_distance`, `focus_distance_scaling`); the lower hull
            // gamma is the documentation's 1.14 raised by 0.07 per decade of peak.
            let mid = input.lightness(luminance: tone.grayTarget * ACESToneScale.normalizedWhite)
            midLightness = mid
            focusDistance = 1.35 + 1.35 * 1.75 * logPeak
            lowerHullGamma = 1.14 + 0.07 * logPeak
            chroma = ACESChromaCompressionKernel(
                limitLightness: jMax, modelGammaInverse: gammaInverse, saturation: saturation,
                saturationThreshold: saturationThreshold, compression: compression,
                normalizationScale: chromaNormalizationScale)
            let compressor = ACESGamutCompressionKernel(
                limitLightness: jMax, midLightness: mid, focusDistance: focusDistance,
                lowerHullGammaInverse: 1 / lowerHullGamma, modelGammaInverse: gammaInverse)
            gamut = compressor
            guard
                let built = ACESGamutTableBuilder(
                    peakLuminance: peakLuminance, limitLightness: jMax, forwardLimit: tone.forwardLimit,
                    reach: reach, limiting: limiting, gamut: compressor
                ).build()
            else { throw .limitingGamutHueOrder }
            tables = built
        }
    }

    public static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.peakLuminance == rhs.peakLuminance && lhs.limitingPrimaries == rhs.limitingPrimaries
            && lhs.behavior == rhs.behavior
    }

    public func hash(into hasher: inout Hasher) {
        hasher.combine(peakLuminance)
        hasher.combine(limitingPrimaries)
        hasher.combine(behavior)
    }

    // MARK: Tables

    /// The table's hue coordinates in degrees, strictly increasing: entry 0 is entry `tableSize` − 360,
    /// entries 1…`tableSize` lie in [0, 360) and include the hues of the limiting gamut's and the reach
    /// gamut's six corners, and the last entry is entry 1 + 360.
    public var hues: [Double] { tables.hues }
    /// The limiting gamut's cusp lightness at each of `hues`.
    public var cuspLightness: [Double] { tables.cuspLightness }
    /// The limiting gamut's cusp colorfulness at each of `hues`, moved out by 1 + 0.27 · 0.12 so the smoothed
    /// boundary approximation encloses the gamut.
    public var cuspColorfulness: [Double] { tables.cuspColorfulness }
    /// The reciprocal of the upper hull gamma at each of `hues`.
    public var upperHullInverseGamma: [Double] { tables.upperHullInverseGamma }
    /// The AP1 reach gamut's colorfulness at `limitLightness`, entry k + 1 at hue k degrees for k in
    /// 0..<`tableSize`; entry 0 repeats entry `tableSize` and the last entry repeats entry 1.
    public var reachColorfulness: [Double] { tables.reachColorfulness }
    /// The offsets from the nominal index (hue / 360 · `tableEntryCount`, plus one) between which the
    /// interval holding a hue is searched for the upper hull gamma.
    public var hueSearchRange: ClosedRange<Int> { tables.searchLower...tables.searchUpper }

    /// The limiting gamut's cusp (lightness, colorfulness) at `hue`, interpolated from the tables.
    public func cusp(hue: Double) -> (lightness: Double, colorfulness: Double) {
        let c = tables.cusp(hue: hue)
        return (c.0, c.1)
    }

    /// The reach colorfulness at `limitLightness` and `hue`, interpolated from the tables.
    public func reachColorfulness(hue: Double) -> Double { tables.reach(hue: hue) }

    /// The reciprocal of the upper hull gamma at `hue`, interpolated from the tables.
    public func upperHullInverseGamma(hue: Double) -> Double { tables.upperHullInverseGamma(hue: hue) }

    // MARK: Chroma compression

    /// The tone-mapped lightness of `lightness`: J → luminance → `toneScale` → J, the tone scale applied to
    /// J alone. Zero and negative J give 0.
    public func toneMappedLightness(_ lightness: Double) -> Double {
        ACESChromaCompressionKernel.toneMappedLightness(
            bounded(lightness), appearance: inputModel.kernel, tone: toneScale.kernel)
    }

    /// The inverse of `toneMappedLightness(_:)`; the tone scale inverse clamps its luminance to
    /// [0, `toneScale.inverseLimit`].
    public func sceneLightness(toneMapped: Double) -> Double {
        ACESChromaCompressionKernel.sceneLightness(
            bounded(toneMapped), appearance: inputModel.kernel, tone: toneScale.kernel)
    }

    /// Chroma compression: (J, M, h) and the tone-mapped J_t → (J_t, compressed M, h). M is rescaled to J_t,
    /// expanded and compressed in proportion to the AP1 cusp fit, and limited by the reach gamut. Where J,
    /// M or J_t is zero or negative, M is 0.
    public func compressChroma(_ jmh: SIMD3<Double>, toneMappedLightness: Double) -> SIMD3<Double> {
        let jt = bounded(toneMappedLightness)
        let m = chroma.compress(
            lightness: bounded(jmh.x), colorfulness: bounded(jmh.y), hue: jmh.z, toneMappedLightness: jt,
            reach: tables.reach(hue: jmh.z))
        return SIMD3(jt, bounded(m), jmh.z)
    }

    /// The inverse of `compressChroma`: (J_t, compressed M, h) and the scene J → (J, M, h). The inverse of
    /// the expansion is defined below its asymptote; beyond it the value passes through unchanged.
    public func decompressChroma(_ jmh: SIMD3<Double>, lightness: Double) -> SIMD3<Double> {
        let j = bounded(lightness)
        let m = chroma.decompress(
            toneMappedLightness: bounded(jmh.x), colorfulness: bounded(jmh.y), hue: jmh.z, lightness: j,
            reach: tables.reach(hue: jmh.z))
        return SIMD3(j, bounded(m), jmh.z)
    }

    /// The tone scale on J followed by chroma compression: scene (J, M, h) → (J_t, compressed M, h).
    public func toneMapAndCompressChroma(_ jmh: SIMD3<Double>) -> SIMD3<Double> {
        compressChroma(jmh, toneMappedLightness: toneMappedLightness(jmh.x))
    }

    /// The inverse of `toneMapAndCompressChroma`.
    public func decompressChromaAndInvertToneMap(_ jmh: SIMD3<Double>) -> SIMD3<Double> {
        decompressChroma(jmh, lightness: sceneLightness(toneMapped: jmh.x))
    }

    // MARK: Gamut compression

    /// Gamut compression: tone-mapped, chroma-compressed (J, M, h) → (J, M, h) on or inside the limiting
    /// gamut's boundary approximation. Each color moves along a line of constant hue toward the J axis,
    /// focused between the cusp and mid gray, so the reach gamut's boundary lands on the limiting gamut's.
    /// J ≤ 0 gives (0, 0, h); M < 0 or J > `limitLightness` gives (J, 0, h).
    public func compressGamut(_ jmh: SIMD3<Double>) -> SIMD3<Double> {
        let h = jmh.z
        let cusp = tables.cusp(hue: h)
        let out = gamut.forward(
            lightness: bounded(jmh.x), colorfulness: bounded(jmh.y), cuspLightness: cusp.0,
            cuspColorfulness: cusp.1, upperHullInverseGamma: tables.upperHullInverseGamma(hue: h),
            reach: tables.reach(hue: h))
        return SIMD3(out.0, out.1, h)
    }

    /// The inverse of `compressGamut`. Above the analytical threshold the compression vector depends on the
    /// uncompressed J, so the inverse solves it in two passes, as the documentation specifies.
    public func decompressGamut(_ jmh: SIMD3<Double>) -> SIMD3<Double> {
        let h = jmh.z
        let cusp = tables.cusp(hue: h)
        let out = gamut.inverse(
            lightness: bounded(jmh.x), colorfulness: bounded(jmh.y), cuspLightness: cusp.0,
            cuspColorfulness: cusp.1, upperHullInverseGamma: tables.upperHullInverseGamma(hue: h),
            reach: tables.reach(hue: h))
        return SIMD3(out.0, out.1, h)
    }

    private func bounded(_ x: Double) -> Double { min(max(x, -Self.magnitudeLimit), Self.magnitudeLimit) }
}

// MARK: - Table construction

/// Builds the tables of one rendering target from its models. Every loop is bounded by a table size, a
/// fixed corner count or a bisection with a fixed tolerance over a fixed interval.
private struct ACESGamutTableBuilder {
    let peakLuminance: Double
    let limitLightness: Double
    let forwardLimit: Double
    let reach: ACESAppearanceModel
    let limiting: ACESAppearanceModel
    let gamut: ACESGamutCompressionKernel<Double>

    static let size = ACESRenderingTarget.tableSize
    static let count = ACESRenderingTarget.tableEntryCount

    /// The cube's corners in hue order: red, yellow, green, cyan, blue, magenta. ACES 2.0 CTL, aces-core
    /// 069b0bc, lib/Lib.Academy.OutputTransform.ctl, generate_unit_cube_cusp_corners.
    static let corners: [SIMD3<Double>] = [[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1]]

    /// Bisection tolerances and search bounds: ACES 2.0 CTL, aces-core 069b0bc,
    /// lib/Lib.Academy.OutputTransform.ctl, `reach_cusp_tolerance`, `display_cusp_tolerance`,
    /// `gamma_minimum`, `gamma_maximum`, `gamma_search_step`, `gamma_accuracy`, and make_reach_m_table's
    /// `search_range`, `search_maximum` and its 1e-2 tolerance.
    static let reachCornerTolerance = 1e-3
    static let cuspTolerance = 1e-7
    static let gammaSearchStep = 0.4
    static let gammaMaximum = 5.0
    static let gammaTolerance = 1e-5
    static let reachSearchStep = 50.0
    static let reachSearchMaximum = 1300.0
    static let reachTolerance = 1e-2
    /// The fractions of the way from the cusp to `limitLightness` at which an upper hull gamma is tested:
    /// ACES 2.0 CTL, aces-core 069b0bc, lib/Lib.Academy.OutputTransform.ctl, `testPositions`.
    static let gammaTestPositions = [0.01, 0.1, 0.5, 0.8, 0.99]
    /// The cusp colorfulness moves out by 1 + `cuspExpansion` · `ACESGamutCompressionKernel.cuspSmoothness`
    /// (documentation, Gamut compression, Boundary intersection).
    static let cuspExpansion = 0.27

    func build() -> ACESGamutTableKernel<Double>? {
        let reachTable = reachColorfulnessTable()
        guard let limitCorners = limitingCorners(), let reachCorners = reachCornerHues() else { return nil }
        let sorted = Self.mergedHues(reachCorners, limitCorners.map(\.jmh.z))
        guard let hues = Self.hueTable(sorted) else { return nil }
        var cuspJ = [Double](repeating: 0, count: Self.count)
        var cuspM = [Double](repeating: 0, count: Self.count)
        let cycle = Self.cycle(limitCorners)
        for i in 1...Self.size {
            let cusp = displayCusp(hue: hues[i], cycle: cycle)
            cuspJ[i] = cusp.x
            cuspM[i] = cusp.y * (1 + Self.cuspExpansion * ACESGamutCompressionKernel<Double>.cuspSmoothness)
        }
        cuspJ[0] = cuspJ[Self.size]
        cuspM[0] = cuspM[Self.size]
        cuspJ[Self.size + 1] = cuspJ[1]
        cuspM[Self.size + 1] = cuspM[1]
        let gammas = upperHullInverseGammaTable(hues: hues, cuspJ: cuspJ, cuspM: cuspM)
        let range = Self.searchRange(hues)
        return ACESGamutTableKernel(
            hues: hues, cuspLightness: cuspJ, cuspColorfulness: cuspM, upperHullInverseGamma: gammas,
            reachColorfulness: reachTable, searchLower: range.lower, searchUpper: range.upper)
    }

    // Reach colorfulness: at each whole degree, the M at `limitLightness` where AP1 RGB first turns negative,
    // found by stepping out and then bisecting (ACES 2.0 CTL, aces-core 069b0bc,
    // lib/Lib.Academy.OutputTransform.ctl, make_reach_m_table).
    func reachColorfulnessTable() -> [Double] {
        var table = [Double](repeating: 0, count: Self.count)
        func outside(_ m: Double, _ hue: Double) -> Bool {
            let rgb = reach.rgb(fromJMh: SIMD3(limitLightness, m, hue))
            return rgb.x < 0 || rgb.y < 0 || rgb.z < 0
        }
        for k in 0..<Self.size {
            let hue = Double(k) * 360 / Double(Self.size)
            var low = 0.0
            var high = low + Self.reachSearchStep
            var isOutside = false
            while !isOutside && high < Self.reachSearchMaximum {
                isOutside = outside(high, hue)
                if !isOutside {
                    low = high
                    high += Self.reachSearchStep
                }
            }
            while high - low > Self.reachTolerance {
                let sample = (high + low) / 2
                if outside(sample, hue) { high = sample } else { low = sample }
            }
            table[k + 1] = high
        }
        table[0] = table[Self.size]
        table[Self.size + 1] = table[1]
        return table
    }

    struct Corner {
        let rgb: SIMD3<Double>
        let jmh: SIMD3<Double>
    }

    /// The six corners in hue order, rotated so the smallest hue comes first, or nil when they do not run
    /// around hue in order.
    static func ordered(_ corners: [Corner]) -> [Corner]? {
        guard corners.allSatisfy({ $0.jmh.x > 0 && $0.jmh.y > 0 }) else { return nil }
        var first = 0
        for i in corners.indices where corners[i].jmh.z < corners[first].jmh.z { first = i }
        let rotated = (0..<corners.count).map { corners[($0 + first) % corners.count] }
        for i in 1..<rotated.count where !(rotated[i - 1].jmh.z < rotated[i].jmh.z) { return nil }
        return rotated
    }

    /// The limiting cube's corners scaled to the peak (ACES 2.0 CTL, aces-core 069b0bc,
    /// lib/Lib.Academy.OutputTransform.ctl, build_limiting_cusp_corners_tables).
    func limitingCorners() -> [Corner]? {
        let scale = peakLuminance / ACESToneScale.normalizedWhite
        return Self.ordered(Self.corners.map { c in Corner(rgb: c * scale, jmh: limiting.jmh(fromRGB: c * scale)) })
    }

    /// The hues of the AP1 corners scaled until their achromatic response reaches that of `limitLightness`
    /// (ACES 2.0 CTL, aces-core 069b0bc, lib/Lib.Academy.OutputTransform.ctl, find_reach_corners_table).
    func reachCornerHues() -> [Double]? {
        let kernel = reach.kernel
        let limitResponse = pow(limitLightness / 100, kernel.inverseExponent)
        let corners = Self.corners.map { direction -> Corner in
            var lower = 0.0
            var upper = forwardLimit
            while upper - lower > Self.reachCornerTolerance {
                let test = (lower + upper) / 2
                if Self.achromaticResponse(kernel, direction * test) < limitResponse { lower = test } else {
                    upper = test
                }
            }
            return Corner(rgb: direction * upper, jmh: reach.jmh(fromRGB: direction * upper))
        }
        return Self.ordered(corners)?.map(\.jmh.z)
    }

    /// The normalized achromatic response A of linear RGB, from which J = 100 · A^(c·z).
    static func achromaticResponse(_ k: ACESAppearanceKernel<Double>, _ rgb: SIMD3<Double>) -> Double {
        let cone = k.rgbToCone.apply((rgb.x, rgb.y, rgb.z))
        func compress(_ v: Double) -> Double { copysign(ACESAppearanceKernel<Double>.compress(abs(v)), v) }
        return k.coneToAab.apply((compress(cone.0), compress(cone.1), compress(cone.2))).0
    }

    /// Merges the two ascending corner hue lists, taking an equal pair once.
    static func mergedHues(_ a: [Double], _ b: [Double]) -> [Double] {
        var merged: [Double] = []
        var i = 0
        var j = 0
        while i < a.count || j < b.count {
            let x = i < a.count ? a[i] : .infinity
            let y = j < b.count ? b[j] : .infinity
            if x == y {
                merged.append(x)
                i += 1
                j += 1
            } else if x < y {
                merged.append(x)
                i += 1
            } else {
                merged.append(y)
                j += 1
            }
        }
        return merged
    }

    /// The hue coordinates: `size` entries as close to one per degree as possible that contain every
    /// corner hue, each run between consecutive corner hues evenly spaced, plus a wrapped copy at each end.
    /// Nil when the result is not strictly increasing. ACES 2.0 CTL, aces-core 069b0bc,
    /// lib/Lib.Academy.OutputTransform.ctl, build_hue_table and build_hue_sample_interval.
    static func hueTable(_ sorted: [Double]) -> [Double]? {
        guard let firstHue = sorted.first, sorted.allSatisfy({ $0 >= 0 && $0 < 360 }) else { return nil }
        // The last table position at or below each corner hue: its rounded hue, never below the previous
        // corner's, with a collision resolved by moving the previous corner down when there is room and this
        // one up otherwise. The first position is 1 unless the first hue is exactly 0.
        var positions = [Int](repeating: 0, count: sorted.count)
        var floor = firstHue == 0 ? 0 : 1
        var last = 0
        for k in sorted.indices {
            var nominal = min(max(Int(sorted[k] * (Double(size) / 360) + 0.5), floor), size - 1)
            if last == nominal {
                if k > 1 && positions[k - 2] != positions[k - 1] - 1 {
                    positions[k - 1] -= 1
                } else {
                    nominal += 1
                }
            }
            positions[k] = min(nominal, size - 1)
            floor = nominal
            last = nominal
        }
        var table = [Double](repeating: 0, count: count)
        func fill(samples: Int, from lower: Double, to upper: Double, at base: Int) {
            guard samples > 0 else { return }
            let delta = (upper - lower) / Double(samples)
            for s in 0..<samples where (1...size).contains(base + s) { table[base + s] = lower + Double(s) * delta }
        }
        fill(samples: positions[0], from: 0, to: sorted[0], at: 1)
        var total = positions[0]
        for k in 1..<sorted.count {
            let samples = positions[k] - positions[k - 1]
            fill(samples: samples, from: sorted[k - 1], to: sorted[k], at: total + 1)
            total += samples
        }
        fill(samples: size - total, from: sorted[sorted.count - 1], to: 360, at: total + 1)
        table[0] = table[size] - 360
        table[size + 1] = table[1] + 360
        for i in 1..<count where !(table[i - 1] < table[i]) { return nil }
        return table
    }

    /// The ordered corners with a wrapped copy at each end, hues shifted by ∓360, so every hue in [0, 360)
    /// lies between two consecutive entries.
    static func cycle(_ corners: [Corner]) -> [Corner] {
        let firstCorner = corners[0]
        let lastCorner = corners[corners.count - 1]
        let before = Corner(
            rgb: lastCorner.rgb, jmh: SIMD3(lastCorner.jmh.x, lastCorner.jmh.y, lastCorner.jmh.z - 360))
        let after = Corner(
            rgb: firstCorner.rgb, jmh: SIMD3(firstCorner.jmh.x, firstCorner.jmh.y, firstCorner.jmh.z + 360))
        return [before] + corners + [after]
    }

    /// The limiting gamut's cusp (J, M) at `hue`: bisection along the cube edge between the two corners
    /// whose hues bracket it (ACES 2.0 CTL, aces-core 069b0bc, lib/Lib.Academy.OutputTransform.ctl,
    /// find_display_cusp_for_hue).
    func displayCusp(hue: Double, cycle: [Corner]) -> SIMD2<Double> {
        var upper = 1
        for i in 1..<cycle.count where cycle[i].jmh.z > hue {
            upper = i
            break
        }
        let lowerCorner = cycle[upper - 1]
        let upperCorner = cycle[upper]
        if lowerCorner.jmh.z == hue { return SIMD2(lowerCorner.jmh.x, lowerCorner.jmh.y) }
        var low = 0.0
        var high = 1.0
        func sample(_ t: Double) -> SIMD3<Double> {
            limiting.jmh(fromRGB: lowerCorner.rgb + t * (upperCorner.rgb - lowerCorner.rgb))
        }
        // A sample's hue in [0, 360) may lie on the far side of the wrap from the bracketing corners; the
        // comparisons against both corner hues keep the search moving toward the bracket.
        while high - low > Self.cuspTolerance {
            let t = (low + high) / 2
            let h = sample(t).z
            if h < lowerCorner.jmh.z {
                high = t
            } else if h >= upperCorner.jmh.z {
                low = t
            } else if h > hue {
                high = t
            } else {
                low = t
            }
        }
        let jmh = sample((low + high) / 2)
        return SIMD2(jmh.x, jmh.y)
    }

    /// For each hue, the smallest gamma (searched in steps of 0.4 below 5, then bisected to 1e-5) whose
    /// upper hull approximation lies above the limiting gamut's peak at every test position, stored as its
    /// reciprocal (ACES 2.0 CTL, aces-core 069b0bc, lib/Lib.Academy.OutputTransform.ctl,
    /// make_upper_hull_gamma_table and evaluate_gamma_fit).
    func upperHullInverseGammaTable(hues: [Double], cuspJ: [Double], cuspM: [Double]) -> [Double] {
        var table = [Double](repeating: 0, count: Self.count)
        let luminanceLimit = peakLuminance / ACESToneScale.normalizedWhite
        let g = gamut
        for i in 1...Self.size {
            let hue = hues[i], cj = cuspJ[i], cm = cuspM[i]
            let focus = g.focusLightness(cuspLightness: cj)
            let threshold = g.analyticalThreshold(cuspLightness: cj)
            let tests = Self.gammaTestPositions.map { position -> (source: Double, slope: Double, cusp: Double) in
                let j = cj + position * (g.limitLightness - cj)
                let gain = g.focusGain(lightness: j, threshold: threshold)
                let source = g.axisIntersection(lightness: j, colorfulness: cm, focus: focus, gain: gain)
                let slope = g.slope(intersection: source, focus: focus, gain: gain)
                let cusp = g.axisIntersection(lightness: cj, colorfulness: cm, focus: focus, gain: gain)
                return (source, slope, cusp)
            }
            func encloses(_ gamma: Double) -> Bool {
                for test in tests {
                    let m = g.gamutBoundary(
                        cuspLightness: cj, cuspColorfulness: cm, upperHullInverseGamma: 1 / gamma,
                        sourceIntersection: test.source, slope: test.slope, cuspIntersection: test.cusp)
                    let rgb = limiting.rgb(fromJMh: SIMD3(test.source + test.slope * m, m, hue))
                    guard rgb.x > luminanceLimit || rgb.y > luminanceLimit || rgb.z > luminanceLimit else {
                        return false
                    }
                }
                return true
            }
            var low = 0.0
            var high = low + Self.gammaSearchStep
            var found = false
            while !found && high < Self.gammaMaximum {
                found = encloses(high)
                if !found {
                    low = high
                    high += Self.gammaSearchStep
                }
            }
            while high - low > Self.gammaTolerance {
                let test = (high + low) / 2
                if encloses(test) { high = test } else { low = test }
            }
            table[i] = 1 / high
        }
        table[0] = table[Self.size]
        table[Self.size + 1] = table[1]
        return table
    }

    /// The narrowest offsets from each entry's nominal index that still contain it (ACES 2.0 CTL, aces-core
    /// 069b0bc, lib/Lib.Academy.OutputTransform.ctl, determine_hue_linearity_search_range).
    static func searchRange(_ hues: [Double]) -> (lower: Int, upper: Int) {
        var lower = 0
        var upper = 1
        for i in 1...size {
            let delta = i - ACESGamutTableKernel<Double>.nominalPosition(hues[i], count: count)
            lower = min(lower, delta)
            upper = max(upper, delta + 1)
        }
        return (lower, upper)
    }
}

// MARK: - Scalar kernels

/// Scalar operations the table lookups need beyond `ACESScalar`, for the CPU `Double` and `Float` ports.
protocol ACESTableScalar: ACESScalar, Comparable {
    /// The value truncated toward zero and limited to [0, `upper`]; NaN gives 0.
    func tableIndex(upTo upper: Int) -> Int
    /// The value rounded to the nearest integer and limited to ±`ACESRenderingTarget.tableEntryCount`;
    /// NaN gives 0.
    var roundedInteger: Int { get }
    /// A hue in degrees wrapped into [0, 360).
    var wrappedHue: Self { get }
}

extension Double: ACESTableScalar {
    func tableIndex(upTo upper: Int) -> Int { isNaN ? 0 : Int(Swift.min(Swift.max(self, 0), Double(upper))) }
    var roundedInteger: Int {
        let limit = Double(ACESRenderingTarget.tableEntryCount)
        return isNaN ? 0 : Int(Swift.min(Swift.max(self, -limit), limit).rounded())
    }
    var wrappedHue: Double {
        var r = truncatingRemainder(dividingBy: 360)
        if r < 0 { r += 360 }
        return r >= 360 ? 0 : r
    }
}

extension Float: ACESTableScalar {
    func tableIndex(upTo upper: Int) -> Int { isNaN ? 0 : Int(Swift.min(Swift.max(self, 0), Float(upper))) }
    var roundedInteger: Int {
        let limit = Float(ACESRenderingTarget.tableEntryCount)
        return isNaN ? 0 : Int(Swift.min(Swift.max(self, -limit), limit).rounded())
    }
    var wrappedHue: Float {
        var r = truncatingRemainder(dividingBy: 360)
        if r < 0 { r += 360 }
        return r >= 360 ? 0 : r
    }
}

/// The hue-indexed tables of one rendering target and their lookups, generic so the `Float` port shares
/// them. Each array has `ACESRenderingTarget.tableEntryCount` entries.
struct ACESGamutTableKernel<S: ACESTableScalar> {
    let hues, cuspLightness, cuspColorfulness, upperHullInverseGamma, reachColorfulness: [S]
    let searchLower, searchUpper: Int

    static var size: Int { ACESRenderingTarget.tableSize }
    static var count: Int { ACESRenderingTarget.tableEntryCount }

    init(
        hues: [S], cuspLightness: [S], cuspColorfulness: [S], upperHullInverseGamma: [S], reachColorfulness: [S],
        searchLower: Int, searchUpper: Int
    ) {
        for table in [hues, cuspLightness, cuspColorfulness, upperHullInverseGamma, reachColorfulness] {
            precondition(table.count == Self.count)
        }
        self.hues = hues
        self.cuspLightness = cuspLightness
        self.cuspColorfulness = cuspColorfulness
        self.upperHullInverseGamma = upperHullInverseGamma
        self.reachColorfulness = reachColorfulness
        self.searchLower = searchLower
        self.searchUpper = searchUpper
    }

    /// The index of a uniform table of `count` entries over [0, 360) that holds `hue`: ⌊hue / 360 · count⌋,
    /// after wrapping (ACES 2.0 CTL, aces-core 069b0bc, lib/Lib.Academy.OutputTransform.ctl,
    /// hue_position_in_uniform_table).
    static func nominalPosition(_ hue: S, count: Int) -> Int {
        (hue.wrappedHue / S(360) * S(Double(count))).tableIndex(upTo: count - 1)
    }

    static func lerp(_ a: S, _ b: S, _ t: S) -> S { a + t * (b - a) }

    /// The reach colorfulness at `hue`, linear between whole degrees.
    func reach(hue: S) -> S {
        let w = hue.wrappedHue
        let base = Self.nominalPosition(w, count: Self.size)
        return Self.lerp(reachColorfulness[base + 1], reachColorfulness[base + 2], w - S(Double(base)))
    }

    /// The cusp (J, M) at `hue`: bisection over the hue coordinates for the interval (h₀, h₁] that holds the
    /// hue, then linear interpolation in it.
    func cusp(hue: S) -> (S, S) {
        let w = hue.wrappedHue
        var low = 0
        var high = Self.size + 1
        var i = 1 + Self.nominalPosition(w, count: Self.size)
        while low + 1 < high {
            if w > hues[i] { low = i } else { high = i }
            i = (low + high) / 2
        }
        let t = (w - hues[high - 1]) / (hues[high] - hues[high - 1])
        return (
            Self.lerp(cuspLightness[high - 1], cuspLightness[high], t),
            Self.lerp(cuspColorfulness[high - 1], cuspColorfulness[high], t)
        )
    }

    /// The upper hull's reciprocal gamma at `hue`: a bisection narrowed to the search range around the hue's
    /// nominal index, then a step from the interval's lower entry weighted by the hue difference in degrees,
    /// as ACES 2.0 CTL, aces-core 069b0bc, lib/Lib.Academy.OutputTransform.ctl, lookup_hue_interval,
    /// interpolation_weight and init_HueDependentGamutParams define it.
    func upperHullInverseGamma(hue: S) -> S {
        let w = hue.wrappedHue
        let nominal = 1 + Self.nominalPosition(w, count: Self.count)
        var low = max(1, nominal + searchLower)
        var high = min(Self.size + 1, nominal + searchUpper)
        var i = min(nominal, Self.size + 1)
        while low + 1 < high {
            if w > hues[i] { low = i } else { high = i }
            i = (low + high) / 2
        }
        high = max(1, high)
        return Self.lerp(upperHullInverseGamma[high - 1], upperHullInverseGamma[high], w - hues[high - 1])
    }

    /// The number of scalars in `coefficients`.
    static var coefficientCount: Int { 5 * count + 2 }

    /// Every scalar in a fixed order: `hues`, `cuspLightness`, `cuspColorfulness`, `upperHullInverseGamma`
    /// and `reachColorfulness`, each `ACESRenderingTarget.tableEntryCount` long, then `searchLower` and
    /// `searchUpper`. A GPU port uploads these and reads the tables from the buffer.
    var coefficients: [S] {
        hues + cuspLightness + cuspColorfulness + upperHullInverseGamma + reachColorfulness
            + [S(Double(searchLower)), S(Double(searchUpper))]
    }

    init(coefficients c: [S]) {
        precondition(c.count == Self.coefficientCount)
        func table(_ k: Int) -> [S] { Array(c[(k * Self.count)..<((k + 1) * Self.count)]) }
        self.init(
            hues: table(0), cuspLightness: table(1), cuspColorfulness: table(2), upperHullInverseGamma: table(3),
            reachColorfulness: table(4), searchLower: c[5 * Self.count].roundedInteger,
            searchUpper: c[5 * Self.count + 1].roundedInteger)
    }
}

/// The per-sample chroma compression, generic so the Float and Metal ports instantiate the same equations.
/// The hue-dependent reach colorfulness comes from `ACESGamutTableKernel.reach(hue:)`.
struct ACESChromaCompressionKernel<S: ACESScalar> {
    /// `J_max`, the J of the peak.
    let limitLightness: S
    /// 1 / (c · z), the appearance model's lightness exponent inverted.
    let modelGammaInverse: S
    let saturation, saturationThreshold, compression, normalizationScale: S

    init(
        limitLightness: S, modelGammaInverse: S, saturation: S, saturationThreshold: S, compression: S,
        normalizationScale: S
    ) {
        self.limitLightness = limitLightness
        self.modelGammaInverse = modelGammaInverse
        self.saturation = saturation
        self.saturationThreshold = saturationThreshold
        self.compression = compression
        self.normalizationScale = normalizationScale
    }

    /// J → luminance → tone scale → J.
    static func toneMappedLightness(_ j: S, appearance: ACESAppearanceKernel<S>, tone: ACESToneKernel<S>) -> S {
        let white = S(ACESToneScale.normalizedWhite)
        return appearance.lightness(luminance: tone.forward(appearance.luminance(lightness: j) / white) * white)
    }

    /// Tone-mapped J → luminance → inverse tone scale → J.
    static func sceneLightness(_ jt: S, appearance: ACESAppearanceKernel<S>, tone: ACESToneKernel<S>) -> S {
        let white = S(ACESToneScale.normalizedWhite)
        return appearance.lightness(luminance: tone.inverse(appearance.luminance(lightness: jt) / white) * white)
    }

    /// The documentation's fit to the AP1 cusp colorfulness over hue in degrees, times the peak factor. The
    /// double- and triple-angle terms are formed from cos h and sin h.
    func normalization(hue: S) -> S {
        let r = hue * S(Double.pi / 180)
        let a = S.cosine(r)
        let b = S.sine(r)
        let cos2 = a * a - b * b
        let sin2 = S(2) * a * b
        let cos3 = S(4) * a * a * a - S(3) * a
        let sin3 = S(3) * b - S(4) * b * b * b
        let fit =
            S(11.34072) * a + S(16.46899) * cos2 + S(7.88380) * cos3 + S(14.66441) * b + S(-6.37224) * sin2
            + S(9.19364) * sin3 + S(77.12896)
        return fit * normalizationScale
    }

    /// The documentation's toe: identity above `limit`, below it the root
    /// (k₃x − k₁ + √((k₃x − k₁)² + 4k₂k₃x)) / 2 with k₂ = max(c₂, 0.001), k₁ = √(c₁² + k₂²) and
    /// k₃ = (limit + k₁) / (limit + k₂). Its inverse, (x² + k₁x) / (k₃(x + k₂)), is defined for x > −k₂, the
    /// forward toe's lower asymptote; at or beyond it the value passes through.
    static func toe(_ x: S, limit: S, _ c1: S, _ c2: S, inverse: Bool) -> S {
        let k2 = S.maximum(c2, S(0.001))
        let k1 = S.squareRoot(c1 * c1 + k2 * k2)
        let k3 = (limit + k1) / (limit + k2)
        return S.below(limit, x, { x }) {
            if inverse {
                return S.below(S(0), x + k2, { (x * x + k1 * x) / (k3 * (x + k2)) }, { x })
            }
            let minusB = k3 * x - k1
            let minusC = k2 * k3 * x
            return S(0.5) * (minusB + S.squareRoot(minusB * minusB + S(4) * minusC))
        }
    }

    /// The normalized limit and toe parameters shared by both directions.
    private func parameters(toneMappedLightness jt: S, hue: S, reach: S)
        -> (norm: S, limit: S, expand: (S, S), compress: (S, S))
    {
        let nJ = jt / limitLightness
        let snJ = S.maximum(S(0), S(1) - nJ)
        let norm = normalization(hue: hue)
        let limit = S.power(nJ, modelGammaInverse) * reach / norm
        return (norm, limit, (snJ * saturation, S.squareRoot(nJ * nJ + saturationThreshold)), (nJ * compression, snJ))
    }

    /// Compressed M for scene (J, M, h), its tone-mapped J_t and the reach colorfulness at h: rescale M by
    /// (J_t / J)^(1 / cz), normalize, expand with the reversed toe toward the reach limit, compress with the toe,
    /// denormalize. 0 when J, M or J_t is not positive.
    func compress(lightness j: S, colorfulness m: S, hue: S, toneMappedLightness jt: S, reach: S) -> S {
        S.below(S(0), S.minimum(S.minimum(j, m), jt), {
            let p = parameters(toneMappedLightness: jt, hue: hue, reach: reach)
            let rescaled = m * S.power(jt / j, modelGammaInverse) / p.norm
            let expanded =
                p.limit
                - Self.toe(p.limit - rescaled, limit: p.limit - S(0.001), p.expand.0, p.expand.1, inverse: false)
            return Self.toe(expanded, limit: p.limit, p.compress.0, p.compress.1, inverse: false) * p.norm
        }, { S(0) })
    }

    /// The inverse of `compress`: scene M for compressed (J_t, M, h) and the scene J.
    func decompress(toneMappedLightness jt: S, colorfulness m: S, hue: S, lightness j: S, reach: S) -> S {
        S.below(S(0), S.minimum(S.minimum(j, m), jt), {
            let p = parameters(toneMappedLightness: jt, hue: hue, reach: reach)
            let uncompressed = Self.toe(m / p.norm, limit: p.limit, p.compress.0, p.compress.1, inverse: true)
            let unexpanded =
                p.limit
                - Self.toe(p.limit - uncompressed, limit: p.limit - S(0.001), p.expand.0, p.expand.1, inverse: true)
            return unexpanded * p.norm * S.power(jt / j, S(0) - modelGammaInverse)
        }, { S(0) })
    }

    /// The number of scalars in `coefficients`.
    static var coefficientCount: Int { 6 }

    /// `limitLightness`, `modelGammaInverse`, `saturation`, `saturationThreshold`, `compression`,
    /// `normalizationScale`.
    var coefficients: [S] {
        [limitLightness, modelGammaInverse, saturation, saturationThreshold, compression, normalizationScale]
    }

    init(coefficients c: [S]) {
        precondition(c.count == Self.coefficientCount)
        self.init(
            limitLightness: c[0], modelGammaInverse: c[1], saturation: c[2], saturationThreshold: c[3],
            compression: c[4], normalizationScale: c[5])
    }
}

/// The per-sample gamut compression in one hue slice, generic so the Float and Metal ports instantiate the
/// same equations. Each step is its own function so a shader emitter can bind every intermediate to a
/// temporary. The hue-dependent cusp, upper hull gamma and reach colorfulness come from
/// `ACESGamutTableKernel`.
struct ACESGamutCompressionKernel<S: ACESScalar> {
    /// `J_max`, the J of the peak.
    let limitLightness: S
    /// The J of the tone scale's gray target.
    let midLightness: S
    let focusDistance: S
    let lowerHullGammaInverse: S
    /// 1 / (c · z), the gamma of the reach boundary approximation.
    let modelGammaInverse: S

    /// The smooth minimum's width relative to the cusp colorfulness (documentation, Gamut compression).
    static var cuspSmoothness: Double { 0.12 }
    /// The focus lightness moves from the cusp toward mid lightness by 1.3 − cusp J / J_max, at most fully.
    /// ACES 2.0 CTL, aces-core 069b0bc, lib/Lib.Academy.OutputTransform.ctl, `cusp_mid_blend`.
    static var cuspMidBlend: Double { 1.3 }
    /// The analytical threshold lies this fraction of the way from the cusp J to J_max (documentation).
    static var focusGainBlend: Double { 0.3 }
    /// The smallest compression threshold, as a fraction of the gamut boundary (documentation).
    static var compressionThreshold: Double { 0.75 }

    init(limitLightness: S, midLightness: S, focusDistance: S, lowerHullGammaInverse: S, modelGammaInverse: S) {
        self.limitLightness = limitLightness
        self.midLightness = midLightness
        self.focusDistance = focusDistance
        self.lowerHullGammaInverse = lowerHullGammaInverse
        self.modelGammaInverse = modelGammaInverse
    }

    /// The J at which the compression vector is horizontal for a hue with cusp lightness `cuspLightness`.
    func focusLightness(cuspLightness cj: S) -> S {
        let blend = S.minimum(S(1), S(Self.cuspMidBlend) - cj / limitLightness)
        return cj + blend * (midLightness - cj)
    }

    /// The J above which the slope gain grows with J, making the inverse iterative.
    func analyticalThreshold(cuspLightness cj: S) -> S { cj + S(Self.focusGainBlend) * (limitLightness - cj) }

    /// The slope gain J_max · focus distance, multiplied above `threshold` by
    /// log₁₀((J_max − threshold) / max(0.0001, J_max − J))² + 1.
    func focusGain(lightness j: S, threshold: S) -> S {
        let gain = limitLightness * focusDistance
        return S.below(threshold, j, {
            let adjustment = S.logTen((limitLightness - threshold) / S.maximum(S(0.0001), limitLightness - j))
            return gain * (adjustment * adjustment + S(1))
        }, { gain })
    }

    /// The J-axis intersection of the compression line through (M, J): the root in [0, J_max] of the
    /// documentation's quadratic, in the form 2c / (−b ± √(b² − 4ac)). Below the focus, where b < 0 that
    /// form cancels, the same root is taken as (−b + √(b² − 4ac)) / 2a.
    func axisIntersection(lightness j: S, colorfulness m: S, focus: S, gain: S) -> S {
        let scaled = m / gain
        let a = scaled / focus
        return S.below(j, focus, {
            let b = S(1) - scaled
            let root = S.squareRoot(b * b + S(4) * a * j)
            return S.below(b, S(0), { (root - b) / (S(2) * a) }, { S(2) * j / (b + root) })
        }, {
            let b = S(0) - (S(1) + scaled + limitLightness * a)
            let c = limitLightness * scaled + j
            let root = S.squareRoot(b * b - S(4) * a * c)
            return S(2) * c / (root - b)
        })
    }

    /// The compression line's slope dJ/dM for J-axis intersection `x`: zero at 0, at the focus and at J_max.
    func slope(intersection x: S, focus: S, gain: S) -> S {
        let direction = S.below(x, focus, { x }, { limitLightness - x })
        return direction * (x - focus) / (focus * gain)
    }

    /// The M at which the line from J-axis intersection `x` with `slope` meets the power-law boundary
    /// through the origin and (`peakM`, `peakJ`), approximated by raising `x` normalized by `reference` to
    /// `gammaInverse` and intersecting straight lines.
    static func boundaryColorfulness(
        intersection x: S, slope: S, gammaInverse: S, peakLightness peakJ: S, peakColorfulness peakM: S,
        reference: S
    ) -> S {
        let shifted = reference * S.power(x / reference, gammaInverse)
        return shifted * peakM / (peakJ - slope * peakM)
    }

    /// The documentation's cubic smooth minimum of width `cuspSmoothness` · `scale`.
    static func smoothMinimum(_ a: S, _ b: S, scale: S) -> S {
        let width = S(cuspSmoothness) * scale
        let h = S.maximum(width - S.magnitude(a - b), S(0)) / width
        return S.minimum(a, b) - h * h * h * width * S(1.0 / 6)
    }

    /// The limiting gamut's boundary M along the line: the smooth minimum of the lower hull (gamma
    /// 1 / `lowerHullGammaInverse` from black) and the upper hull (`upperHullInverseGamma` from J_max).
    func gamutBoundary(
        cuspLightness cj: S, cuspColorfulness cm: S, upperHullInverseGamma: S, sourceIntersection: S, slope: S,
        cuspIntersection: S
    ) -> S {
        let lower = Self.boundaryColorfulness(
            intersection: sourceIntersection, slope: slope, gammaInverse: lowerHullGammaInverse, peakLightness: cj,
            peakColorfulness: cm, reference: cuspIntersection)
        let upper = Self.boundaryColorfulness(
            intersection: limitLightness - sourceIntersection, slope: S(0) - slope,
            gammaInverse: upperHullInverseGamma, peakLightness: limitLightness - cj, peakColorfulness: cm,
            reference: limitLightness - cuspIntersection)
        return Self.smoothMinimum(lower, upper, scale: cm)
    }

    /// Reach-mode compression of M: identity up to the threshold max(0.75, gamut / reach) · gamut, then a
    /// Reinhard curve that maps the reach boundary onto the gamut boundary. The inverse holds at the curve's
    /// asymptote beyond its range.
    static func remap(_ m: S, gamut: S, reach: S, inverse: Bool) -> S {
        let proportion = S.maximum(gamut / reach, S(compressionThreshold))
        let threshold = proportion * gamut
        return S.below(threshold, m, {
            S.below(proportion, S(1), {
                let gamutOffset = gamut - threshold
                let reachOffset = reach - threshold
                let scale = reachOffset / (reachOffset / gamutOffset - S(1))
                let d = (m - threshold) / scale
                if inverse { return threshold + S.below(d, S(1), { scale * (d / (S(1) - d)) }, { scale }) }
                return threshold + scale * d / (S(1) + d)
            }, { m })
        }, { m })
    }

    /// One compression (or inverse) of (J, M) along its line, with the slope gain taken at `gainLightness`.
    /// A non-positive gamut boundary gives (J, 0).
    func compress(
        lightness j: S, colorfulness m: S, gainLightness jx: S, cuspLightness cj: S, cuspColorfulness cm: S,
        upperHullInverseGamma: S, reach: S, inverse: Bool
    ) -> (S, S) {
        let focus = focusLightness(cuspLightness: cj)
        let gain = focusGain(lightness: jx, threshold: analyticalThreshold(cuspLightness: cj))
        let source = axisIntersection(lightness: j, colorfulness: m, focus: focus, gain: gain)
        let slope = slope(intersection: source, focus: focus, gain: gain)
        let cusp = axisIntersection(lightness: cj, colorfulness: cm, focus: focus, gain: gain)
        let boundary = gamutBoundary(
            cuspLightness: cj, cuspColorfulness: cm, upperHullInverseGamma: upperHullInverseGamma,
            sourceIntersection: source, slope: slope, cuspIntersection: cusp)
        let reachBoundary = Self.boundaryColorfulness(
            intersection: source, slope: slope, gammaInverse: modelGammaInverse, peakLightness: limitLightness,
            peakColorfulness: reach, reference: limitLightness)
        let remapped = Self.remap(m, gamut: boundary, reach: reachBoundary, inverse: inverse)
        return (
            S.below(S(0), boundary, { source + remapped * slope }, { j }),
            S.below(S(0), boundary, { remapped }, { S(0) })
        )
    }

    /// J ≤ 0 gives (0, 0); M < 0 or J > J_max gives (J, 0); otherwise `core`.
    private func guarded(lightness j: S, colorfulness m: S, _ core: (S, S)) -> (S, S) {
        let lightness = S.below(m, S(0), { j }, { S.below(limitLightness, j, { j }, { core.0 }) })
        let colorfulness = S.below(m, S(0), { S(0) }, { S.below(limitLightness, j, { S(0) }, { core.1 }) })
        return (S.below(S(0), j, { lightness }, { S(0) }), S.below(S(0), j, { colorfulness }, { S(0) }))
    }

    func forward(
        lightness j: S, colorfulness m: S, cuspLightness cj: S, cuspColorfulness cm: S, upperHullInverseGamma: S,
        reach: S
    ) -> (S, S) {
        let core = compress(
            lightness: j, colorfulness: m, gainLightness: j, cuspLightness: cj, cuspColorfulness: cm,
            upperHullInverseGamma: upperHullInverseGamma, reach: reach, inverse: false)
        return guarded(lightness: j, colorfulness: m, core)
    }

    /// The inverse: above the analytical threshold, a first inverse pass estimates the uncompressed J that
    /// sets the slope gain of the second.
    func inverse(
        lightness j: S, colorfulness m: S, cuspLightness cj: S, cuspColorfulness cm: S, upperHullInverseGamma: S,
        reach: S
    ) -> (S, S) {
        func pass(_ jx: S) -> (S, S) {
            compress(
                lightness: j, colorfulness: m, gainLightness: jx, cuspLightness: cj, cuspColorfulness: cm,
                upperHullInverseGamma: upperHullInverseGamma, reach: reach, inverse: true)
        }
        let jx = S.below(analyticalThreshold(cuspLightness: cj), j, { pass(j).0 }, { j })
        return guarded(lightness: j, colorfulness: m, pass(jx))
    }

    /// The number of scalars in `coefficients`.
    static var coefficientCount: Int { 5 }

    /// `limitLightness`, `midLightness`, `focusDistance`, `lowerHullGammaInverse`, `modelGammaInverse`.
    var coefficients: [S] { [limitLightness, midLightness, focusDistance, lowerHullGammaInverse, modelGammaInverse] }

    init(coefficients c: [S]) {
        precondition(c.count == Self.coefficientCount)
        self.init(
            limitLightness: c[0], midLightness: c[1], focusDistance: c[2], lowerHullGammaInverse: c[3],
            modelGammaInverse: c[4])
    }
}

extension ACESGamutTableKernel: Sendable where S: Sendable {}
extension ACESChromaCompressionKernel: Sendable where S: Sendable {}
extension ACESGamutCompressionKernel: Sendable where S: Sendable {}
