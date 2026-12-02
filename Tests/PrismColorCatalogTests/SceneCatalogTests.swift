import Foundation
import PrismColorCore
import Testing
import simd

@testable import PrismColorCatalog

private let sceneEntries = ProfileCatalog.sceneWorkingSpaces + ProfileCatalog.cameraSpaces

private func definition(_ id: String) throws -> VideoDefinition {
    let entry = try #require(sceneEntries.first { $0.id == id }, "\(id)")
    guard case .generated(_, .video(let video)) = entry.provenance else { throw ColorError("Expected a typed space.") }
    return video
}

/// RGB to CIE XYZ at the encoding's own white, recovered from the public Bradford D50 matrix.
private func nativeMatrix(_ encoding: RGBEncoding) -> simd_double3x3 {
    Colorimetry.bradford(from: Colorimetry.d50, to: encoding.tone.white.xyz()) * encoding.toD50
}

private func maxDifference(_ m: simd_double3x3, _ rows: [[Double]]) -> Double {
    (0..<3).flatMap { r in (0..<3).map { c in abs(m[c][r] - rows[r][c]) } }.max() ?? .infinity
}

/// Linear values of the conversion matrix, read column by column from unit inputs.
private func conversionMatrix(from source: String, to destination: String) throws -> simd_double3x3 {
    let conversion = try EncodingConversion(from: definition(source).signal, to: definition(destination).signal)
    return simd_double3x3(
        columns: (conversion.convert([1, 0, 0]), conversion.convert([0, 1, 0]), conversion.convert([0, 0, 1])))
}

/// Frozen engine output for each scene-referred catalog space.
/// `matrix`: RGB → XYZ at the space's own white. `decoded`: codes (0.5, 0.4, 0.3) in the space converted to
/// ACES2065-1. `encoded`: ACES2065-1 (0.25, 0.18, 0.10) converted to the space's codes.
private let fixtures: [(id: String, matrix: [[Double]], decoded: SIMD3<Double>, encoded: SIMD3<Double>)] = [
    (
        "scene.aces2065-1",
        [
            [0.95255239593818586, 2.6040545498458977e-17, 9.3678631660442735e-05],
            [0.34396644976507496, 0.72816609661348564, -0.07213254637856073],
            [-6.5718277452760782e-19, 6.3031841926524123e-18, 1.0088251843515856],
        ], [0.5, 0.4, 0.3], [0.25, 0.18, 0.1]
    ),
    (
        "scene.acescg",
        [
            [0.66245418110850529, 0.13400420645643316, 0.15618768700490773],
            [0.27222871678091448, 0.67408176581114809, 0.053689517407937051],
            [-0.0055746494903941091, 0.0040607335289828276, 1.0103391003129971],
        ], [0.45315831791851974, 0.3949260245200496, 0.29929734451897516],
        [0.29879503767035065, 0.18261530997728281, 0.10076482628057298]
    ),
    (
        "scene.acescct",
        [
            [0.66245418110850529, 0.13400420645643316, 0.15618768700490773],
            [0.27222871678091448, 0.67408176581114809, 0.053689517407937051],
            [-0.0055746494903941091, 0.0040607335289828276, 1.0103391003129971],
        ], [0.38639722265778842, 0.15855725181062644, 0.04315253792505671],
        [0.45532123821011294, 0.41477623442830541, 0.36581415718993804]
    ),
    (
        "scene.davinci-wg",
        [
            [0.7006223920936715, 0.14877481512319687, 0.10105871983480315],
            [0.27411851090664885, 0.87363189594043633, -0.14775040684708571],
            [-0.098962912883231113, -0.13789532507554322, 1.3259159887186525],
        ], [0.4664235240100289, 0.41535889896267597, 0.26892287723475466],
        [0.28216657670803724, 0.17105512034794607, 0.12111736172768778]
    ),
    (
        "scene.davinci-wg-intermediate",
        [
            [0.7006223920936715, 0.14877481512319687, 0.10105871983480315],
            [0.27411851090664885, 0.87363189594043633, -0.14775040684708571],
            [-0.098962912883231113, -0.13789532507554322, 1.3259159887186525],
        ], [0.7226852169416933, 0.37495069421667565, 0.030330877334874193],
        [0.38203449653960792, 0.33087460683945341, 0.296186441072746]
    ),
    (
        "scene.awg3",
        [
            [0.63800761928372551, 0.2147038563371024, 0.097744451430843857],
            [0.29195377899971636, 0.82384104151069082, -0.11579482051040742],
            [0.0027982790319461175, -0.067034235688959457, 1.1532937074168916],
        ], [0.45965476118190385, 0.41883008380913206, 0.29415505429538008],
        [0.29849056059818224, 0.16229607306214838, 0.10329012568144764]
    ),
    (
        "scene.awg4",
        [
            [0.70485832040723206, 0.12976029517046314, 0.11583731147397645],
            [0.25452417640402691, 0.78147773271200183, -0.036001909116029018],
            [3.7419579214599593e-18, 1.5920793638646706e-17, 1.0890577507598782],
        ], [0.46463375123592243, 0.4009041259043763, 0.29981459184814957],
        [0.28447899181569603, 0.17926334381062267, 0.10015971933032879]
    ),
    (
        "scene.rec709-linear",
        [
            [0.41239079926595934, 0.35758433938387807, 0.18048078840183424],
            [0.21263900587151022, 0.71516867876775581, 0.0721923153607337],
            [0.019330818715591822, 0.11919477979462598, 0.95053215224966048],
        ], [0.42630639577615537, 0.39939149200536272, 0.31435653176951445],
        [0.38732829777935035, 0.16826440409438712, 0.085779430771024553]
    ),
    (
        "scene.p3-d65-linear",
        [
            [0.48657094864821615, 0.26566769316909317, 0.19821728523436241],
            [0.2289745640697487, 0.69173852183650608, 0.079286914093744984],
            [-3.5889505649013591e-17, 0.045113381858902638, 1.0439443689009755],
        ], [0.43249832937858079, 0.39685228662790245, 0.30398730417015513],
        [0.34843612536875579, 0.17553605454243171, 0.096902379672346661]
    ),
    (
        "scene.rec2020-linear",
        [
            [0.63695804830129121, 0.14461690358620841, 0.168880975164172],
            [0.26270021201126698, 0.6779980715188707, 0.059301716469861945],
            [5.4326211125679648e-17, 0.028072693049087442, 1.0609850577107907],
        ], [0.45166507236359121, 0.39518544338756689, 0.30240887750325901],
        [0.30213326738317825, 0.1824639050478995, 0.09798202594481624]
    ),
    (
        "camera.slog3-sgamut3",
        [
            [0.70648271319231892, 0.12880104979055765, 0.11517216406879513],
            [0.27097967081349211, 0.78660641122090491, -0.057586082034397572],
            [-0.0096778453861961489, 0.0046000374925199324, 1.0941355586535546],
        ], [0.34225970713742754, 0.17204336233680392, 0.057188031768582108],
        [0.45930173583822048, 0.40753481464457375, 0.35136470174603152]
    ),
    (
        "camera.slog3-sgamut3cine",
        [
            [0.59908392075832717, 0.24892551611542368, 0.10244649017792067],
            [0.21507582011558737, 0.88506850174372809, -0.10014432185931577],
            [-0.032065849544505774, -0.027658390679491513, 1.1487819909838755],
        ], [0.31494267243257146, 0.17040801775320666, 0.046854940520071935],
        [0.46556703621605938, 0.40749924177062896, 0.35728788102511788]
    ),
    (
        "camera.logc3-ei800-awg3",
        [
            [0.63800761928372551, 0.2147038563371024, 0.097744451430843857],
            [0.29195377899971636, 0.82384104151069082, -0.11579482051040742],
            [0.0027982790319461175, -0.067034235688959457, 1.1532937074168916],
        ], [0.40161988926039305, 0.23645511386819482, 0.064830280946263821],
        [0.44316602163963636, 0.38047221365430622, 0.33527039919748702]
    ),
    (
        "camera.logc4-awg4",
        [
            [0.70485832040723206, 0.12976029517046314, 0.11583731147397645],
            [0.25452417640402691, 0.78147773271200183, -0.036001909116029018],
            [3.7419579214599593e-18, 1.5920793638646706e-17, 1.0890577507598782],
        ], [1.7868780822486017, 0.74301859336242071, 0.2328400376560224],
        [0.31634081429535882, 0.27806525490328415, 0.23331560475421162]
    ),
    (
        "camera.log3g10-rwg",
        [
            [0.7352752459058588, 0.068609410613961141, 0.14657127053185187],
            [0.28669409949993491, 0.84297913401697522, -0.12967323351691024],
            [-0.079680856878367651, -0.34734321699442955, 1.5160818246326755],
        ], [0.88828353667649684, 0.41715698546645313, -0.02690625856331327],
        [0.37305944169584382, 0.32945878133305717, 0.30208077447938919]
    ),
    (
        "camera.vlog-vgamut",
        [
            [0.67964446987847416, 0.15221141243975456, 0.11860004473344299],
            [0.26068555009037359, 0.77489446332965883, -0.035580013420032891],
            [-0.0093101982175133446, -0.0046124670436289107, 1.1029804160210201],
        ], [0.30696724037610645, 0.14814047931877056, 0.046018485575170485],
        [0.4710766656150529, 0.42167857258506725, 0.3674529473000554]
    ),
    (
        "camera.bmdfilm5-bmdwg5",
        [
            [0.60653037221314576, 0.22040809533759823, 0.12347900045836878],
            [0.26798940707297408, 0.83273087862234896, -0.10072028569532318],
            [-0.029442166015309745, -0.086610606966300671, 1.2048607644426026],
        ], [0.51486076079546172, 0.26398321753837978, 0.035539868373239358],
        [0.42846301028126804, 0.37666458281293225, 0.34229735292491964]
    ),
    (
        "camera.flog-fgamut",
        [
            [0.63695804830129121, 0.14461690358620841, 0.168880975164172],
            [0.26270021201126698, 0.6779980715188707, 0.059301716469861945],
            [5.4326211125679648e-17, 0.028072693049087442, 1.0609850577107907],
        ], [0.19059229557348095, 0.11521995506484933, 0.052456430707222626],
        [0.53151777416815005, 0.46117865335571817, 0.37874367575849399]
    ),
    (
        "camera.flog2-fgamut",
        [
            [0.63695804830129121, 0.14461690358620841, 0.168880975164172],
            [0.26270021201126698, 0.6779980715188707, 0.059301716469861945],
            [5.4326211125679648e-17, 0.028072693049087442, 1.0609850577107907],
        ], [0.39669906803126004, 0.19977840493753821, 0.072861659738408413],
        [0.44352288684991542, 0.39236788186546201, 0.33151708096034649]
    ),
    (
        "camera.nlog-bt2020",
        [
            [0.63695804830129121, 0.14461690358620841, 0.168880975164172],
            [0.26270021201126698, 0.6779980715188707, 0.059301716469861945],
            [5.4326211125679648e-17, 0.028072693049087442, 1.0609850577107907],
        ], [0.38586108143052761, 0.23970783120029426, 0.10118188273432781],
        [0.42985329633857888, 0.36525380806365249, 0.3002137253967696]
    ),
    (
        "camera.dlog-dgamut",
        [
            [0.64817196863381499, 0.19405814982075523, 0.1082258085971014],
            [0.28300466236124305, 0.81319605639173564, -0.096200718752979059],
            [-0.018258365313628545, -0.08316777849460931, 1.1904838945681162],
        ], [0.36518078341896171, 0.20959637357557451, 0.052119243902517501],
        [0.45138160824730739, 0.39084492596873555, 0.34581991019574521]
    ),
]

@Test func sceneEntriesHaveStableIDsAndTypedDefinitions() throws {
    #expect(sceneEntries.map(\.id) == fixtures.map(\.id))
    #expect(Set(sceneEntries.map(\.id)).count == sceneEntries.count)
    let sceneIDs = Set(sceneEntries.map(\.id))
    let existing = ProfileCatalog.entries.filter { !sceneIDs.contains($0.id) }
    let existingIDs = Set(existing.map(\.id))
    let existingNames = Set(existing.map(\.commonName))
    #expect(sceneIDs.isSubset(of: Set(ProfileCatalog.entries.map(\.id))))
    for entry in sceneEntries {
        #expect(ProfileCatalog.entry(id: entry.id)?.id == entry.id)
        #expect(entry.id.hasPrefix("scene.") || entry.id.hasPrefix("camera."))
        #expect(!existingIDs.contains(entry.id) && !existingNames.contains(entry.commonName), "\(entry.id)")
        #expect(entry.displayName == "Prism " + entry.commonName)
        let video = try definition(entry.id)
        #expect(video.reference == .scene && video.signal.tone.reference == .scene)
        #expect(video.white == .relativeScene(1) && video.displayModel == nil)
        #expect(video.signal.tone.range == 0...1 && video.signal.tone.referenceWhite == .relative(1))
        #expect(try entry.linearVariant() == nil)
        #expect(throws: ColorError.self) { try entry.generatedProfile() }
        let linear = video.signal.tone.transfer == .gamma(1)
        guard case .scene(let signal) = entry.representation else {
            Issue.record("\(entry.id) is not scene-referred")
            continue
        }
        #expect(signal == (linear ? .linear : .log))
    }
    // The older typed V-Log entry keeps its ID, Rec.709 primaries and unqualified representation.
    let legacy = try #require(ProfileCatalog.entry(id: "video.709-vlog"))
    guard case .extended(qualified: false) = legacy.representation else {
        Issue.record("video.709-vlog")
        return
    }
    #expect(legacy.sceneSignal == nil)
}

@Test func acesAndArriSpacesRequestCAT02() throws {
    for entry in sceneEntries {
        let adaptation = try definition(entry.id).signal.adaptation
        let cat02 = entry.id.contains("aces") || entry.id.contains("awg")
        #expect(adaptation == (cat02 ? .cat02 : .bradford), "\(entry.id)")
    }
}

/// Frozen RGB → XYZ matrices and one decode and encode conversion per space.
/// Matrices: absolute 1e-14, a few ulps of the derivation. Decoded ACES2065-1 values are scene-linear: relative
/// error 1e-12 above a floor of 1e-12, absolute below it. Encoded codes: 1e-12 absolute, about 4e-9 12-bit code
/// values (docs/video.md "Accuracy budgets"); linear spaces use the scene-linear bound. Round trips: 1e-12 absolute in the starting domain,
/// except D-Log below.
@Test func sceneSpacesMatchFrozenFixtures() throws {
    let aces = try definition("scene.aces2065-1").signal
    func close(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> Bool {
        (0..<3).allSatisfy { abs(a[$0] - b[$0]) <= max(1e-12, 1e-12 * abs(b[$0])) }
    }
    for fixture in fixtures {
        let signal = try definition(fixture.id).signal
        #expect(maxDifference(nativeMatrix(signal), fixture.matrix) <= 1e-14, "\(fixture.id)")
        let toACES = try EncodingConversion(from: signal, to: aces)
        let fromACES = try EncodingConversion(from: aces, to: signal)
        let decoded = toACES.convert(SIMD3(0.5, 0.4, 0.3))
        let encoded = fromACES.convert(SIMD3(0.25, 0.18, 0.10))
        #expect(close(decoded, fixture.decoded), "\(fixture.id) decode \(decoded)")
        #expect(close(encoded, fixture.encoded), "\(fixture.id) encode \(encoded)")
        // DJI publishes a rounded inverse, so D-Log decode and encode differ by up to 1.6e-7 (2e-4 10-bit codes).
        let roundTrip = fixture.id == "camera.dlog-dgamut" ? 2e-7 : 1e-12
        #expect(simd_reduce_max(simd_abs(fromACES.convert(decoded) - SIMD3(0.5, 0.4, 0.3))) <= roundTrip, "\(fixture.id)")
        #expect(simd_reduce_max(simd_abs(toACES.convert(encoded) - SIMD3(0.25, 0.18, 0.10))) <= roundTrip, "\(fixture.id)")
    }
}

/// Derived RGB → XYZ matrices against the matrices each owner publishes. The bound is half a unit in the last
/// published decimal unless a comment gives the measured excess.
@Test func derivedMatricesMatchPublishedMatrices() throws {
    let published: [(id: String, toXYZ: [[Double]], fromXYZ: [[Double]]?, tolerance: Double)] = [
        // DaVinci Resolve 17 Wide Gamut Intermediate v1.1, p. 3, "DaVinci WG RGB -> XYZ" and "XYZ -> DaVinci WG RGB".
        (
            "scene.davinci-wg",
            [
                [0.70062239, 0.14877482, 0.10105872], [0.27411851, 0.87363190, -0.14775041],
                [-0.09896291, -0.13789533, 1.32591599],
            ],
            [
                [1.51667204, -0.28147805, -0.14696363], [-0.46491710, 1.25142378, 0.17488461],
                [0.06484905, 0.10913934, 0.76141462],
            ], 5e-9
        ),
        // ALEXA Log C Curve – Usage in VFX, Appendix "ALEXA Wide Gamut RGB" (p. 10).
        (
            "scene.awg3",
            [[0.638008, 0.214704, 0.097744], [0.291954, 0.823841, -0.115795], [0.002798, -0.067034, 1.153294]],
            [[1.789066, -0.482534, -0.200076], [-0.639849, 1.396400, 0.194432], [-0.041532, 0.082335, 0.878868]],
            5e-7
        ),
        // ARRI LogC4 Specification (23 January 2025), §4.3.1, Eq. 5a (18 decimals; bound covers Double rounding).
        (
            "scene.awg4",
            [
                [0.704858320407232064, 0.129760295170463003, 0.115837311473976537],
                [0.254524176404027025, 0.781477732712002049, -0.036001909116029039],
                [0.000000000000000000, 0.000000000000000000, 1.089057750759878429],
            ], nil, 1e-15
        ),
        // RED 915-0187 Rev C, p. 1, "Matrices to and from XYZ". Measured 8.3e-7 forward: one unit in RED's
        // sixth decimal.
        (
            "camera.log3g10-rwg",
            [[0.735275, 0.068609, 0.146571], [0.286694, 0.842979, -0.129673], [-0.079681, -0.347343, 1.516081]],
            [[1.412807, -0.177523, -0.151771], [-0.486203, 1.290697, 0.157401], [-0.037139, 0.286376, 0.687680]],
            1e-6
        ),
        // Panasonic V-Log/V-Gamut Reference Manual, §4.2 "Gamut Conversion Matrix".
        (
            "camera.vlog-vgamut",
            [[0.679644, 0.152211, 0.118600], [0.260686, 0.774894, -0.035580], [-0.009310, -0.004612, 1.102980]],
            [[1.589012, -0.313204, -0.180965], [-0.534053, 1.396011, 0.102458], [0.011179, 0.003194, 0.905535]],
            5e-7
        ),
        // Blackmagic Generation 5 Color Science Technical Reference, p. 2.
        (
            "camera.bmdfilm5-bmdwg5",
            [[0.606530, 0.220408, 0.123479], [0.267989, 0.832731, -0.100720], [-0.029442, -0.086611, 1.204861]],
            [[1.866382, -0.518397, -0.234610], [-0.600342, 1.378149, 0.176732], [0.002452, 0.086400, 0.836943]],
            5e-7
        ),
        // DJI D-Log/D-Gamut white paper Rev.1.0, p. 7. Measured 1.8e-4: DJI's four-decimal matrices differ from the
        // two-decimal primaries by about two units in the last place, more than rounding explains.
        (
            "camera.dlog-dgamut",
            [[0.6482, 0.1940, 0.1082], [0.2830, 0.8132, -0.0962], [-0.0183, -0.0832, 1.1903]],
            [[1.7257, -0.4314, -0.1917], [-0.6025, 1.3906, 0.1671], [-0.0156, 0.0905, 0.8489]], 2e-4
        ),
    ]
    for matrix in published {
        let native = nativeMatrix(try definition(matrix.id).signal)
        #expect(maxDifference(native, matrix.toXYZ) <= matrix.tolerance, "\(matrix.id)")
        if let inverse = matrix.fromXYZ {
            #expect(maxDifference(native.inverse, inverse) <= matrix.tolerance, "\(matrix.id) inverse")
        }
    }
}

/// Engine conversions against the owners' published AP0 and AP1 matrices.
@Test func acesConversionsMatchPublishedMatrices() throws {
    // Academy ACEScg specification, Equations 1 and 2 (TRA1 and TRA2, ten significant digits: bound 5e-11).
    let tra1: [[Double]] = [
        [1.4514393161, -0.2365107469, -0.2149285693], [-0.0765537734, 1.1762296998, -0.0996759264],
        [0.0083161484, -0.0060324498, 0.9977163014],
    ]
    let tra2: [[Double]] = [
        [0.6954522414, 0.1406786965, 0.1638690622], [0.0447945634, 0.8596711185, 0.0955343182],
        [-0.0055258826, 0.0040252103, 1.0015006723],
    ]
    #expect(maxDifference(try conversionMatrix(from: "scene.aces2065-1", to: "scene.acescg"), tra1) <= 5e-11)
    #expect(maxDifference(try conversionMatrix(from: "scene.acescg", to: "scene.aces2065-1"), tra2) <= 5e-11)
    // ARRI LogC4 Specification §4.3.2, Eq. 6a: AWG4 → AP0 with CAT02 (18 decimals; bound covers Double rounding).
    let awg4: [[Double]] = [
        [0.750957362824734131, 0.144422786709757084, 0.104619850465508965],
        [0.000821837079380207, 1.007397584885003194, -0.008219421964383583],
        [-0.000499952143533471, -0.000854177231436971, 1.001354129374970370],
    ]
    #expect(maxDifference(try conversionMatrix(from: "scene.awg4", to: "scene.aces2065-1"), awg4) <= 1e-14)
    // ALEXA Log C Curve – Usage in VFX, Appendix: ALEXA Wide Gamut RGB → ACES. Measured 5.1e-7, one unit in
    // ARRI's sixth decimal.
    let awg3: [[Double]] = [
        [0.680205, 0.236137, 0.083658], [0.085415, 1.017471, -0.102886], [0.002057, -0.062563, 1.060506],
    ]
    #expect(maxDifference(try conversionMatrix(from: "scene.awg3", to: "scene.aces2065-1"), awg3) <= 1e-6)
}

@Test func logC3ExposureIndicesHaveTheirOwnEntries() throws {
    let listed = try #require(sceneEntries.first { $0.id == "camera.logc3-ei800-awg3" })
    let ei800 = try #require(LogC3ExposureIndex(800))
    #expect(ProfileCatalog.logC3(exposureIndex: ei800).id == listed.id)
    for value in [160, 200, 250, 320, 400, 500, 640, 800, 1000, 1280, 1600] {
        let index = try #require(LogC3ExposureIndex(value))
        let entry = ProfileCatalog.logC3(exposureIndex: index)
        #expect(entry.id == "camera.logc3-ei\(value)-awg3")
        #expect(ProfileCatalog.entry(id: entry.id)?.id == entry.id)
        guard case .generated(_, .video(let video)) = entry.provenance else {
            Issue.record("\(entry.id)")
            continue
        }
        #expect(video.signal.tone.transfer == .log(.logC3(index)))
        // Mid gray is 0.18 exposure value at every index.
        #expect(abs(video.signal.tone.transfer.decode(LogCurve.logC3(index).encode(0.18)) - 0.18) <= 1e-12)
        #expect(maxDifference(nativeMatrix(video.signal), fixtures[12].matrix) <= 1e-14)
    }
    for id in ["camera.logc3-ei2000-awg3", "camera.logc3-ei-awg3", "camera.logc3-eiabc-awg3", "camera.logc3-ei800"] {
        #expect(ProfileCatalog.entry(id: id) == nil, "\(id)")
    }
}

@Test func logTransfersRequireRelativeSceneLight() throws {
    #expect(throws: ColorError.self) { try GrayEncoding(transfer: .log(.sLog3)) }
    #expect(throws: ColorError.self) {
        try GrayEncoding(transfer: .log(.sLog3), reference: .scene, referenceWhite: .candelasPerSquareMetre(100))
    }
    #expect(throws: Never.self) { try GrayEncoding(transfer: .log(.sLog3), reference: .scene) }
}

@Test func logTransferDispatchesToTheLogCurve() {
    var curves: [LogCurve] = [
        .sLog3, .logC4, .acesCCT, .davinciIntermediate, .log3G10, .canonLog2, .canonLog3, .blackmagicFilmGen5,
        .fLog, .fLog2, .nLog, .dLog,
    ]
    curves += [160, 800, 1600].compactMap { LogC3ExposureIndex($0).map(LogCurve.logC3) }
    for curve in curves {
        let transfer = TransferFunction.log(curve)
        for x in stride(from: -0.1, through: 1.2, by: 0.01) {
            #expect(transfer.decode(x).bitPattern == curve.decode(x).bitPattern, "\(curve) \(x)")
            #expect(transfer.encode(x).bitPattern == curve.encode(x).bitPattern, "\(curve) \(x)")
        }
        let samples: [Float] = [-0.05, 0, 0.18, 0.5, 1, 4]
        #expect(transfer.decode(samples) == curve.decode(samples))
        #expect(transfer.encode(samples) == curve.encode(samples))
        for encoding in [false, true] {
            #expect(
                transfer.metalExpression(input: "x", encoding: encoding)
                    == curve.metalExpression(input: "x", encoding: encoding))
        }
    }
    // Frozen 18% gray in normalized code values, absolute 1e-12: S-Log3 is Sony's 420 / 1023 exactly; LogC4
    // rounds to 0.2784, ARRI LogC4 Specification Appendix B.
    #expect(abs(TransferFunction.log(.sLog3).encode(0.18) - 0.41055718475073316) <= 1e-12)
    #expect(abs(TransferFunction.log(.logC4).encode(0.18) - 0.27839583654826527) <= 1e-12)
}

/// BT.2100-3 Note 5f at the nominal production range (400, 1 000, 2 000 cd/m²) and the extended formula
/// outside it. Unitless; frozen to 1e-12 absolute.
@Test func hlgSystemGammaFollowsBT2100() {
    let expected: [(Double, Double)] = [
        (100, 0.84590663089296836), (400, 1.0328651963577442), (1000, 1.2), (2000, 1.326432598178872),
        (4000, 1.4811851999999999), (10000, 1.702315536266557),
    ]
    for (peak, gamma) in expected {
        #expect(abs((HLGDisplay.systemGamma(peak: peak) ?? .nan) - gamma) <= 1e-12, "\(peak)")
    }
    #expect(HLGDisplay.systemGamma(peak: 1000) == 1.2)
    // Each formula matches its own expression: 1.2 + 0.42 log10(Lw / 1000) and 1.2 × 1.111^log2(Lw / 1000).
    #expect(abs((HLGDisplay.systemGamma(peak: 2000) ?? .nan) - (1.2 + 0.42 * log10(2.0))) <= 1e-15)
    #expect(abs((HLGDisplay.systemGamma(peak: 4000) ?? .nan) - 1.2 * 1.111 * 1.111) <= 1e-15)
    for invalid in [0, -100, Double.infinity, .nan] { #expect(HLGDisplay.systemGamma(peak: invalid) == nil) }
}

/// The scene-referred decision table in `docs/catalog.md`.
@Test func sceneCapabilityDecisions() throws {
    struct Subject: ProfileCapabilitySource {
        let colorModel: ProfileColorModel
        let representation: ProfileRepresentation
    }
    func expected(_ signal: SceneSignal, _ format: SampleFormat, _ operation: ProfileOperation) -> Bool {
        switch operation {
        case .openPreserving: true
        case .createDocument, .display: false
        case .convertTo: format.isFloat
        case .assign, .export: format.isFloat || (signal == .log && format.bits >= 10)
        }
    }
    for signal in [SceneSignal.linear, .log] {
        for format in SampleFormat.allCases {
            for operation in ProfileOperation.allCases {
                let rgb = Subject(colorModel: .rgb, representation: .scene(signal))
                let decision = profileCapability(rgb, mode: .rgb, format: format, operation: operation)
                #expect((decision == .allowed) == expected(signal, format, operation), "\(signal) \(format) \(operation)")
                if let depth = [8, 16, 32].first(where: { SampleFormat(documentDepth: $0) == format }) {
                    #expect(profileCapability(rgb, mode: .rgb, depth: depth, operation: operation) == decision)
                }
                let gray = Subject(colorModel: .gray, representation: .scene(signal))
                #expect(
                    (profileCapability(gray, mode: .gray, format: format, operation: operation) == .allowed)
                        == (operation == .openPreserving))
            }
        }
        for depth in [1, 10, 12, 24, 64] {
            let rgb = Subject(colorModel: .rgb, representation: .scene(signal))
            #expect(profileCapability(rgb, mode: .rgb, depth: depth, operation: .export) != .allowed)
            #expect(profileCapability(rgb, mode: .rgb, depth: depth, operation: .openPreserving) == .allowed)
        }
    }
    // Catalog entries take the same decisions.
    let acescg = try #require(sceneEntries.first { $0.id == "scene.acescg" })
    let slog3 = try #require(sceneEntries.first { $0.id == "camera.slog3-sgamut3" })
    #expect(profileCapability(acescg, mode: .rgb, format: .float16, operation: .convertTo) == .allowed)
    #expect(profileCapability(acescg, mode: .rgb, format: .uint16, operation: .export) != .allowed)
    #expect(profileCapability(slog3, mode: .rgb, format: .uint10, operation: .export) == .allowed)
    #expect(profileCapability(slog3, mode: .rgb, format: .uint8, operation: .export) != .allowed)
    #expect(profileCapability(slog3, mode: .rgb, format: .float32, operation: .display) != .allowed)
}

/// The format form gives the depth form's decisions for ICC representations; float16 and 10- or 12-bit integers
/// add decisions only where the table in `docs/catalog.md` lists them.
@Test func sampleFormatsKeepDocumentDepthDecisions() {
    struct Subject: ProfileCapabilitySource {
        let colorModel: ProfileColorModel
        let representation: ProfileRepresentation
    }
    let kinds: [ProfileRepresentation] = [.standard, .linear, .extended(qualified: true), .extended(qualified: false)]
    for mode in [ProfileColorModel.gray, .rgb, .cmyk] {
        for kind in kinds {
            let subject = Subject(colorModel: mode, representation: kind)
            for operation in ProfileOperation.allCases {
                for depth in [8, 16, 32] {
                    let format = SampleFormat(documentDepth: depth)!
                    #expect(
                        profileCapability(subject, mode: mode, format: format, operation: operation)
                            == profileCapability(subject, mode: mode, depth: depth, operation: operation))
                }
                for format in [SampleFormat.uint10, .uint12] {
                    #expect(
                        (profileCapability(subject, mode: mode, format: format, operation: operation) == .allowed)
                            == (operation == .openPreserving))
                }
                var halfFloat = operation == .openPreserving
                if case .linear = kind, mode != .cmyk { halfFloat = true }
                #expect(
                    (profileCapability(subject, mode: mode, format: .float16, operation: operation) == .allowed)
                        == halfFloat)
            }
        }
    }
    #expect(SampleFormat(documentDepth: 12) == nil)
    #expect(SampleFormat.allCases.map(\.bits) == [8, 10, 12, 16, 16, 32])
}
