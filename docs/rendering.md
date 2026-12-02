# Video display rendering

This guide covers the transforms from scene or display light to a display, and the `ColorPipeline` that
composes them with input and look stages. See [Video](video.md) for the signal, source fetch and GPU runtime,
[Looks and grading](looks.md) for look stages, and [Scopes](scopes.md) for signal analysis.

## ACES 2.0 appearance model and tone scale

The ACES 2.0 Output Transform renders in JMh, a simplified Hellwig 2022 appearance model, and tone-maps J
alone. The Academy's documentation (docs.acescentral.com, Output Transforms) describes both in prose and
tabulates the tone scale; the Academy's Apache-2.0 CTL in `aces-aswf/aces-core` at commit
`069b0bc3e1f6c62820f19fdae2fecec3f4fc0f80` (`ACES2.referenceCommit`) defines every equation and constant the
documentation leaves out, and with it `VideoBehaviorVersion.v1` for ACES 2.0. `ACESAppearance.swift` derives
both in this engine's structure and cites the CTL file and function for each value only the CTL states.

`ACESAppearanceModel` takes linear RGB in its `ACESPrimaries`, with (1, 1, 1) the white at the viewing
condition's reference luminance, and returns J (100 at that white), M and h in degrees in [0, 360]. The
Output Transform's input is AP0 (`ACESAppearanceModel.outputTransformInput`: AP0, white 100 cd/m²,
`L_A` = 100 cd/m², `Y_b` = 20, dim surround c = 0.59, N_c = 0.9); the model also evaluates in AP1 and in a
display's limiting primaries. It adapts fully to its primaries' white. Input with a non-positive achromatic
response returns (0, 0, 0); the inverse saturates each compressed cone response at 0.99, and negative J
mirrors positive J. `lightness(luminance:)` and `luminance(lightness:)` are the achromatic shortcuts in
cd/m². Magnitudes beyond 1e30 are clamped, so finite input always gives finite output. `ACESViewingConditions`
and `ACESSurround` validate their values (luminances in (0, 10000] cd/m², surround between CIE 159's dark and
average conditions) and throw `ACESParameterError`.

`ACESToneScale` maps relative scene luminance (0.18 mid gray) to display luminance in cd/m² for a peak in
48…10000 cd/m² (48 is the lowest Academy preset): a Michaelis–Menten curve with exponent 1.15 and a flare
term 0.04, whose roof-hit scene value moves from 128 at 100 cd/m² to 896 at 10000 cd/m² and maps exactly to
the peak. Zero and negative input give 0; the inverse clamps its input to [0, `inverseLimit`]. It reproduces
the documentation's table at 100, 500, 1000, 2000 and 4000 cd/m² (for example 0.18 → 10.000, 1.0 → 45.757,
2.0 → 63.988 cd/m² at 100 cd/m²) to its three printed decimals. `grayTarget`, the CTL's 10.013 cd/m² raised by
0.14 of itself per doubling of the peak, is the gamut mapper's reference and sits slightly above where the
curve places mid gray.

The per-sample math is generic over `CurveScalar` (extended by `ACESScalar` with square root, minimum,
two-argument arctangent, emitted as `precise::atan2` because the fast form returns NaN at (0, 0), cosine and
sine), so the `Float` and Metal stages instantiate the same equations from
the kernels' coefficient lists. `ACESAppearanceTests` checks the documentation table, round trips, anchors and
bounds, and freezes `.v1` fixtures.

## ACES 2.0 chroma and gamut compression

`ACESRenderingTarget` (`PrismColorCore/ACESGamutMapping.swift`) is one ACES 2.0 rendering target: a peak in
48…10000 cd/m² and limiting primaries with their white (for example 1000 cd/m² P3-D65). It holds the tone scale,
the AP0 input model, the AP1 reach model and the limiting model, and the chroma compressor and gamut compressor of
the Academy's documentation (docs.acescentral.com, Output Transforms → Technical details → Chroma compression and
Gamut compression). The pinned CTL (`ACES2.referenceCommit`) defines the focus lightness, the focus distance, the
lower hull's peak dependence and every table; the source cites the CTL file and function for each value only the
CTL states.

Every operation works in input-model JMh: J and M for J ≥ 0, M ≥ 0, any hue (wrapped to [0, 360) for lookups,
returned unchanged); J and M are clamped to ±1e30. The Output Transform runs AP0 clamped through AP1 to
[0, `toneScale.forwardLimit`] → `inputModel.jmh(fromRGB:)` → `toneMapAndCompressChroma` → `compressGamut` →
`limitingModel.rgb(fromJMh:)`, then white limiting and the display encoding. `decompressGamut` and
`decompressChromaAndInvertToneMap` run it backwards.

- Tone mapping replaces J with J_t. Chroma compression keeps J_t and h, rescales M by (J_t / J)^(1/cz), normalizes it by the
  documentation's AP1 cusp fit, expands it with the reversed toe toward the AP1 reach limit, compresses it with
  the toe, and denormalizes. It is exactly invertible; past the inverse expansion's asymptote, which no forward
  output reaches, the value passes through.
- Gamut compression moves a color along a line of constant hue whose slope is zero at the focus J (between the
  cusp and mid gray), at black and at J_max. It approximates the limiting boundary with a lower gamma hull and a
  hue-dependent upper gamma hull, joined by a smooth minimum around a cusp moved out by 1 + 0.27 · 0.12.
  Reach-mode Reinhard compression then maps the AP1 boundary onto it. J ≤ 0 gives black; M < 0 or J > J_max
  gives an achromatic color. Above the analytical threshold the inverse takes two passes. For the
  J-axis intersection above the focus, the quadratic's constant is `J_max · (M / gain) + J`.
- Each table has 360 nominal entries and a wrapped copy at each end (362). The strictly increasing hue
  grid includes every limiting and reach corner hue and indexes cusp J, cusp M and reciprocal upper-hull
  gamma. Reach M at J_max uses its own uniform grid at whole degrees. Construction uses bounded bisection
  and takes about 6 ms per target in the reference measurement.

`.v1` reproduces the pinned CTL to about 1e-13, including three behaviors of the CTL itself. Its upper-hull
gamma lookup selects the wrong table interval for part of the hue circle and weights by raw degrees, so gamut
compression steps along hue (up to 0.03 of peak per 0.05° on P3 1000 cd/m²); reach compression switching to
identity makes another step near 275° on P3 1000. Output is not strictly inside the cube: the moved-out boundary
leaves up to 0.17 of peak above it for SDR and 0.34 for Rec.2020 4000 deep blues, which white limiting clamps.
Where the CTL is undefined (a hue of exactly 360, a read past
the table, the inverse expansion beyond its asymptote, uninitialized table entries with duplicate corner hues)
the engine wraps, clamps or passes through, and it takes the stable root of the focus quadratic. The kernels are
generic over `ACESScalar`; their coefficient lists (6, 5 and 5 · 362 + 2 scalars) are what the GPU stage uploads.
`ACESGamutMappingTests` measures all of these and freezes `.v1` fixtures for SDR Rec.709 100 and PQ 1000 P3-D65
and Rec.2020.

## ACES 2.0 Output Transform

`ACESOutputTransform` (`PrismColorCore/ACESOutputTransform.swift`, stage `.aces2Output`) is one complete ACES 2.0
Output Transform: an `ACESRenderingTarget` followed by white limiting, white scaling and the matrix to the
encoding primaries, forward or inverse. The steps around the rendering follow the pinned CTL
(`lib/Lib.Academy.DisplayEncoding.ctl`); each preset's parameters are those of its file in `aces-aswf/aces-output`
at `ACES2.presetCommit` (`6d8f9071a67b044bac0fbcb3d51ad0543f065e66`). `ACESOutputTransform.preset(_:inverse:behavior:)`
builds a transform from an `ACESOutputPreset`, whose raw value is the Academy preset name. `reversed()` gives the other direction
with the same tables.

| Preset | Peak | Limiting / creative white | Encoding |
| --- | --- | --- | --- |
| `Rec709-D65_100nit_in_Rec709-D65_BT1886`, `Rec709-D60_…` | 100 | Rec.709, D65 or ACES white | Rec.709 D65, BT.1886 |
| `P3-D65_100nit_in_P3-D65_sRGB-Piecewise`, `P3-D60_…` | 100 | P3, D65 or ACES white | P3 D65, sRGB piecewise |
| `P3-D65_{500,1000,2000,4000}nit_in_Rec2100-D65_ST2084` | as named | P3 D65 | Rec.2100, PQ |
| `Rec2100-D65_{500,1000,2000,4000}nit_in_Rec2100-D65_ST2084` | as named | Rec.2020 D65 | Rec.2100, PQ |
| `P3-D65_1000nit_in_Rec2100-D65_HLG` | 1000 | P3 D65 | Rec.2100, HLG 1000 cd/m² |

Forward, the stage takes linear AP0 (relative scene light) and returns display-linear RGB in the encoding
primaries in absolute cd/m², before the transfer function. The limiting RGB is clamped to [0, peak / 100],
multiplied by `whiteScale`, converted by `limitToDisplay` (RGB → XYZ → RGB, no chromatic adaptation), clamped
below at 0 and scaled by 100. A D65 preset renders ACES neutrals to D65 (`whiteScale` 1); a D60 preset keeps the
ACES white and scales it so its largest encoding channel reaches the peak. Output passes the peak only through a
negative entry of `limitToDisplay` (P3-D65 in Rec.2100: blue up to 1.0012 × peak). The inverse takes
display-linear cd/m², converts to the limiting primaries, undoes the white scale with a clamp to [0, 1] when white
is scaled, clamps to [0, peak / 100] and renders backwards to AP0. Negative AP0 renders as the CTL renders it: AP1
is clamped to [0, `forwardLimit`], so negative AP1 channels count as zero. Input beyond ±1e30 is first scaled down
along its direction, and finite input gives finite output. The Academy's D60 HDR presets are not offered: their
inverse caps the unscaled limiting RGB at 100 cd/m².

`encoding` (`ACESDisplayEncoding`) is the display encoding as data: `primaries` (with the calibration white),
`transfer` and `transferFunction`, and `encodingStages` / `decodingStages`, the existing plan stages that add and
remove it. BT.1886 (zero black), gamma 2.2 and sRGB piecewise scale by 1/100 and apply the curve. The sRGB curve
is the CTL's continuous `moncurve` (gamma 2.4, offset 0.055), an ICC type 3 parametric curve, not
`TransferFunction.sRGB` (they differ by up to 2.5e-5 near linear 0.003), so ACES output uses `encodingStages`. PQ
encodes absolute cd/m². HLG applies `.hlgDisplay(peak: 1000, gamma: 1.2, inverse: true)` and the HLG OETF, the
CTL's PQ → HLG conversion. For codes outside [0, 1] the decoding stages follow the engine's curves (BT.1886 floors
at 0) rather than the CTL's.

The `Double` reference, the `Float` port and the Metal stage share one generic kernel. The Metal stage appends
1,953 coefficients (four matrices, five scalars, the input and limiting appearance kernels, the tone, chroma and
gamut kernels, then the 5 × 362 + 2 table scalars). It emits one temporary per kernel operation, so the source is
the same for every preset in a direction (about 15 KB forward, 18 KB inverse), with the three table lookups as
bounded searches (at most 12 steps). On the device the forward stage stays within 4e-4 relative of the `Double`
reference above 1% of peak and 1e-5 of peak below it, the 12-bit display signal within 0.5 codes, and SDR within
ΔE00 3e-4 p99. Display → inverse → forward returns within 2e-4 of peak wherever the inverse lands inside AP1;
where it lands outside AP1 (saturated edges of the wide HDR gamuts) the forward AP1 clamp makes the round trip
lossy, as in the CTL. The uber kernel runs the forward stage, at most one per plan, and not the inverse. `ACESOutputTransformTests` compares with the
Academy reference renders when they are under `Local/` (skipping otherwise) and freezes `.v1` fixtures for SDR
Rec.709, PQ 1000 P3-D65 and Rec.2020, and HLG 1000.

## Reference gamut compression

`GamutCompression` (`PrismColorCore/GamutCompression.swift`, stage `.gamutCompress`) is the ACES 1.3
Reference Gamut Compression on straight, relative scene-linear ACEScg RGB
([specification, Equations 2–5 and 4b](https://docs.acescentral.com/rgc/specification/)). `.reference` compresses
and `.reference(inverse: true)` decompresses, both at `VideoBehaviorVersion.v1`. `evaluate` and
`evaluateFloat` share the equations the stage emits for Metal; the plan carries alpha beside RGB.

The reference thresholds are (0.815, 0.803, 0.880), the limits (1.147, 1.264, 1.312) and the power 1.2, in R,
G, B order. The distance of each channel from the achromatic maximum is normalized by its magnitude;
channels at or below their thresholds pass through exactly, so neutrals are untouched, and each forward
limit maps to a distance of one. Decompression passes a channel through at or above the inverse asymptote,
where the inverse is undefined. A zero maximum maps RGB to zero; a negative maximum normalizes by its
magnitude. Custom parameters need thresholds in [0, 1), limits above 1, a positive power, and curve
coefficients and inverse bounds representable in `Double` and `Float`. The Metal stage reads thresholds, scales,
power, reciprocal power and the inverse bounds from `curves`; only the direction selects the emitted equations, so
parameter edits keep the source. On the device the stage stays within
1e-5 relative of the `Double` reference above 0.1 and 1e-6 absolute below it, in both directions.

## BT.2390 EETF

`BT2390ToneMap` (`PrismColorCore/ToneMapping.swift`, stage `.bt2390ToneMap`) is the PQ display-mapping EETF of
Report ITU-R BT.2390, whose steps [Report ITU-R BT.2408-9 (03/2026)](https://www.itu.int/pub/R-REP-BT.2408)
Annex 5 defines (Report ITU-R BT.2390-12 §5.4 refers display mapping there). It maps content mastered between
LB and LW to a display between Lmin (including ambient) and Lmax, HDR to SDR or HDR to a lower-peak HDR display.

- Domains: display-linear BT.2020 RGB in absolute cd/m² (the PQ EOTF's output) in and out.
- Normalization (Step 1): E1 = (EOTF_PQ⁻¹[L] − EOTF_PQ⁻¹[LB]) / (EOTF_PQ⁻¹[LW] − EOTF_PQ⁻¹[LB]), clamped to
  [0, 1]; minLum and maxLum normalize Lmin and Lmax the same way.
- Step 2: KS = 1.5 maxLum − 0.5, b = minLum.
- Steps 3–4: E2 = E1 below KS and P[E1] from KS to 1, with T = (E1 − KS)/(1 − KS) and
  P = (2T³ − 3T² + 1)KS + (T³ − 2T² + T)(1 − KS) + (−2T³ + 3T²)maxLum.
  The black lift is E3 = E2 + b(1 − E2)⁴.
- Step 5: E4 = E3 (EOTF_PQ⁻¹[LW] − EOTF_PQ⁻¹[LB]) + EOTF_PQ⁻¹[LB], decoded with the PQ EOTF.
- Color: `.v1` applies the EETF to maxRGB (Annex 5 option 5): M1 = max(R, G, B) with negative channels set to
  zero, M2 = EOTF_PQ(EETF(EOTF_PQ⁻¹(M1))), output (R, G, B) × M2 / M1. Table A5-1 lists maxRGB as one of the two
  options that stay in the target color volume, and the only one that preserves chromaticity and maintains
  bright colored lights; R′G′B′ changes hue, and ICtCp, Y′C′BC′R and YRGB need gamut mapping. A sample with no
  positive channel maps to the neutral target black.
- Outside [LB, LW] the stage holds the end points: below LB is the target black, above LW the curve's end.
  With a knee and b > 0, the source peak maps to normalized PQ maxLum + b(1 − maxLum)⁴, slightly above
  Lmax after decoding. With no knee it maps to the source peak.
- Validation: 0 ≤ LB < LW ≤ 10 000 and 0 ≤ Lmin < Lmax ≤ 10 000 cd/m², KS ≥ 0 (the 1:1 region exists) and
  b < 0.25 (E3 increases). Source and target blacks default to 0 cd/m². A target peak at or above the
  source peak has no knee.
- The Metal stage reads the normalized PQ endpoints, black lift and knee from `curves` and selects the knee at
  run time, so changing the endpoints keeps the source.
- `apply(_:)` is the CPU reference; `luminance(_:)` maps one luminance. On the device the stage stays within
  1e-4 relative of the reference (the `Float` PQ decode near white) and ΔE00 0.0015 for SDR targets.

## BT.2408 graphics white

`BT2408` gives the levels of Report ITU-R BT.2408-9 for SDR graphics and content on HDR timelines:

| Function | Value | Source |
| --- | --- | --- |
| `graphicsWhite()` | 203 cd/m² (HDR Reference White, also diffuse and Graphics White) | §2.1, Table 1 |
| `graphicsWhiteHLGSignal()` | 0.75 (75 %HLG; 58 %PQ) | Table 1 |
| `pqDisplayLight(fromSDR:)` | SDR relative display light × 203 cd/m² | §5.1.2 linear scaling 2.03 |
| `hlgSceneLight(fromSDRDisplay:)` | × 203 cd/m², inverse BT.2100 HLG OOTF at 1 000 cd/m², γ 1.2 | §5.1.3.1, §5.1.3.3 gain 0.203 |
| `hlgSceneLight(fromSDRScene:)` | SDR scene light (E = E′²) × OETF_HLG⁻¹(0.75) | §5.1.4.1 gain 0.265 |

SDR input is relative to SDR white (1.0). Both HLG mappings put SDR white at 75 %HLG.

## Prism Filmic

`PrismFilmic` (stage `.filmicView`) uses the inset, shaper, sigmoid and outset defined below.

**Domains.** Input is scene-linear BT.2020 RGB (D65, ITU-R BT.2100-3 Table 2 primaries), 0.18 at mid gray
and 1.0 at diffuse white. Output is display-linear BT.2020 in cd/m², each channel in [0, P], so a matrix
reaches any display.

**Parameters.** P peak (cd/m²); Yg mid-gray luminance; γ contrast; Eb black exposure (stops below 0.18 where
display black is reached); Es shoulder start (stops above 0.18); Ep peak exposure (stops above 0.18 where P is
reached); a inset and a′ outset fractions.

**1. Inset.** Each BT.2020 primary moves the fraction a of the way to D65 in CIE 1931 xy:
p′ = w + (1 − a)(p − w). With NPM(·) the normalized primary matrix to D65, M_in = NPM(BT.2020)⁻¹ NPM(p′).
It maps (1, 1, 1) to itself and pulls saturated values toward white before the curve.

**2. Log shaper.** Per channel, u = clamp((log2(max(x, 0.18 · 2^Eb)) − log2(0.18 · 2^Eb)) / (Ep − Eb), 0, 1):
log2 exposure over [Eb, Ep] stops around 0.18. Mid gray is at u_g = −Eb/(Ep − Eb), the shoulder at
u_s = (Es − Eb)/(Ep − Eb).

**3. Sigmoid.** S is display-linear relative to P.

- Toe and mid-tones, u ≤ u_s. S(u) = (Yg/P) · (2^(γ(Ep−Eb)u) − 1) / (2^(−γEb) − 1).
  The offset puts black at Eb, and the denominator keeps S(u_g) = Yg/P.
- shoulder, u > u_s: S(u) = 2^(−Δ · w^s), w = (1 − u)/(1 − u_s), Δ = log2(P / Ys), where Ys = P · S(u_s) is the toe luminance at
  u_s and s = γ_s (Ep − Es)/Δ with γ_s = γ / (1 − 2^(γ(Eb − Es))), the log-log slope there. The pieces join with
  equal value and slope, S(1) = 1 with zero slope, and S is nondecreasing.

**4. Outset.** M_out = (NPM(BT.2020)⁻¹ NPM(p″))⁻¹, with p″ the primaries moved by a′; with a′ = a it is the
exact inverse of the inset and restores mid-tone saturation. Output = clamp(M_out S, 0, 1) · P.

**Validation.** Finite values, 0 < Yg < P ≤ 10 000, 0 < γ ≤ 4, Eb < 0 ≤ Es < Ep, γ(Ep − Eb) ≤ 64 (`Float`
range of the toe), Ys < P, finite s > 1 and 0 ≤ a, a′ ≤ 0.9. The derived toe scale must be finite and positive,
and the inset and outset matrices must be finite. Peak and mid gray must be normal `Float` values, since the Metal
stage carries them as `Float` coefficients.

**Presets** (`.v1`):

| | `sdr()` | `hdr(peak:)` |
| --- | --- | --- |
| P | 100 cd/m² | 400 … 10 000 cd/m², default 1 000 |
| Yg | 100 (1.099 · 0.18^0.45 − 0.099)^2.4 = 11.6992 cd/m² | 203 · 0.18^1.2 = 25.9312 cd/m² |
| γ | 2.4 · 0.45 · 1.099 · 0.18^0.45 / (1.099 · 0.18^0.45 − 0.099) = 1.341413 | 1.2 |
| Eb | −12 (scene 4.39e-5) | −12 |
| Es | +1 | log2(1/0.18) = 2.4739 (diffuse white) |
| Ep | +6.5 (scene 16.29) | Es + 7 (scene 128) |
| a = a′ | 0.3 | 0.3 |
| Derived Δ, s | 1.75409, 4.20605 | 2.30039, 3.65158 (1 000 cd/m²) |

- SDR mid gray and contrast are the level and log-log slope at 0.18 of the reference SDR chain: the ITU-R
  BT.709-6 OETF (Table 1 item 1.2), then the BT.1886 zero-black EOTF on a 100 cd/m² display. The shoulder
  starts one stop above gray and reaches the peak 6.5 stops above it. Diffuse white renders at 72.08 cd/m².
- HDR contrast is the BT.2100-3 HLG system gamma at 1 000 cd/m², 1.2. Diffuse white renders at 203.008 cd/m²
  (BT.2408-9 Graphics White, plus 4e-5 from the toe's normalization) and mid gray at 25.93 cd/m² (Table 1:
  26). Up to diffuse white the curve uses the BT.2408 HLG chain's power with the toe offset and normalization.
  Above diffuse white the shoulder rolls 7 stops into the remaining headroom.
- The 30% inset gives highly saturated values a path to white through the shoulder. With zero inset
  and outset, pure BT.2020 blue stays at 0.0593 P in luminance once its blue channel reaches P.

**Behavior.** Neutrals stay neutral and nondecreasing. At 0.18 the output is Yg. Display black is reached exactly at
0.18 · 2^Eb and held below it, and P exactly at 0.18 · 2^Ep and held above it. Any finite input, negatives
included, gives a finite output in [0, P]. The Metal stage reads the inset and outset matrices, the shaper and
sigmoid coefficients and the peak from `curves`, so presets and custom values share one source. In the
mid-tones the power-law term dominates the black offset, and tested saturated ramps show xy drift
below 1.4e-4. Through the shoulder, channels compress at
different rates on the way to white: CIELAB hue drift on saturated ramps (relative to P, where L* ≥ 10 and
chroma ≥ 30% of the ramp's maximum) is at most 25.2° for SDR (BT.709 red) and 23.8° for HDR 1 000 (BT.2020
red), mean 10.5° and 9.4°. On the device it stays within 3.1e-4 relative of the CPU reference and ΔE00
0.00015 for SDR. Tests: `Tests/PrismColorMetalTests/ToneMappingTests.swift`.

## ColorPipeline

`ColorPipeline` (`PrismColorCore/ColorPipeline.swift`) composes source → working space → optional Reference Gamut
Compression → looks (CDL, LUT, grade, in that order) → view transform → display or export encoding into one
`TransformPlan`, so the CPU `Double` reference, `MetalProgram`, `FusedVideoKernel` and, where every stage fits, the
uber kernel run the same plan. It adds no color math: conversions between declared `RGBEncoding`s are
`EncodingConversion` plans without their identities (`.gamma(1)` transfers and exact identity matrices), and two
encodings with the same primaries, white, transfer, range, reference and reference white are one domain. The
pipeline converts from the current domain straight into each slot's encoding. Every option is checked before any
stage is built and throws `ColorPipelineError`; the composed plan is limited to 1,024 stages. It takes `behavior:`
(`.v1`).

| Slot | Options and domains |
| --- | --- |
| Source | `.scene(E)`: code values in E (the catalog's `camera.*` and `scene.*` spaces). `.video(descriptor, encoding:)`: the straight R′G′B′ after the fetch and `signalStages()`, decoded by the declared encoding; `.video(descriptor)` derives the encoding from the descriptor's CICP tags and throws for code points the engine does not model. `.plan(P, output:)`: a caller plan returning three channels, such as `SceneBridge.inspectPlan()` with its linear target |
| Working space | Any `RGBEncoding`; looks without an encoding use `gradingSpace` (the working space by default) |
| Gamut compression | `.gamutCompress` on linear ACEScg (`ColorPipeline.acesCG`) |
| Looks | `.cdl`, `.lut` (`FloatLookupTable` or a compiled `.cube`/CLF plan, in the encoding the caller states), `.grade` (any three-channel plan) and `operations`, grade stages each in its own encoding (the grading space when nil): `.primaryGrade`, `.liftGammaGain`, `.toneCurves`, `.hueCurves`, `.cdl` and `.qualifiedGrade` |
| View | `.aces`: linear AP0 in, display-linear cd/m² in the preset's encoding primaries out. `.prismFilmic`: scene-linear BT.2020 in, display-linear BT.2020 cd/m² out. `.bt2390`: display-linear BT.2020 cd/m² in and out, for display-referred HDR. `.bypass` |
| Display gamut mapping | `displayGamutMapping`: `.automatic` (default), `.off` or `.custom(GamutCompression)`; a forward `.gamutCompress` in straight target display-linear RGB after the primaries conversion and before the output transfer |
| Display | `.rec709BT1886(white:)` (V = (L / white)^(1/2.4)) and `.displayP3(white:)` (IEC 61966-2-1) default to 100 cd/m². Other options are `.rec2100PQ(peak:)`, `.rec2100HLG` (inverse BT.2100 OOTF at 1000 cd/m², γ 1.2, then the OETF), `.extendedLinearDisplayP3(sdrWhite:)` and `.extendedLinearRec2020(sdrWhite:)` (cd/m² / sdrWhite), and `.export(E)`. The optional `displayStages` follow. |

- **Log range**: log curves take code / (2^bits − 1). For a narrow-range `.video` source with a `.log` or `.vLog`
  transfer, `.codeValues` (default) adds one affine stage that maps the range-decoded R′G′B′ back to code /
  (2^bits − 1), using `VideoRangeTransform`'s luma pedestal and excursion, so S-Log3 code 420 decodes to 0.18
  whatever the flag. `.rangeDecoded` passes the range-decoded signal for files that store the full-range
  log curve rescaled into narrow range.
- **ACES views** use the preset's own `encoding.encodingStages`; the display must be that encoding (Rec.709 and
  Display P3 at white 100). Other views use `.sRGB` for Display P3. EDR outputs convert the preset's display light
  like any other view.
- **Validation**: scene light, or a PQ or HLG source to SDR, without a view throws `missingViewTransform`; a scene
  or display mismatch at a slot throws `incompatibleEncodings`; a view peak above the display (SDR white, PQ peak,
  1000 cd/m² for HLG) throws `viewPeakExceedsDisplay`. SDR and EDR white and PQ peak must be finite and
  positive, with PQ peak at most 10,000 cd/m². A CICP PQ or HLG transfer must match the declared transfer.
  Slots that carry a behavior version must match the pipeline's version.
- **Grading weights**: `ColorPipeline.luminanceWeights(for:)` is an encoding's luminance row
  (`LiftGammaGain.luminanceWeights(_:)`; AP1 gives 0.2722287, 0.6740818, 0.0536895). Wheels, `ToneCurves` luma and
  `ZoneMasks` default to BT.709, and the pipeline never rewrites a caller's stage: pass these weights when building
  them for an ACEScct, ACEScg or linear Rec.2020 operation. `PrimaryGrade` already defaults to its encoding's row.
  DaVinci Wide Gamut's row has a negative blue weight (0.2741185, 0.8736319, −0.1477504), which the wheels and tone
  curves reject.
- **Grading encodings**: hue curves and an OKLCh qualifier, at the top level or inside a qualified grade, need a
  zero-origin linear encoding with a relative reference white whose primaries and white are exactly their
  `OKLabPrimaries` (BT.709 or BT.2020, D65), such as `linearRec2020`; otherwise the look throws
  `incompatibleEncodings(.grade)`. A `PrimaryGrade`, at either level, must be built for the encoding its look runs
  in (same primaries, white, transfer, range and reference), or the look throws the same error. Every grading stage's behavior version, and a qualified grade's qualifier and
  inner stages, must match the pipeline's (`behaviorMismatch`).
- **Display gamut mapping**: `.automatic` adds one stage for Prism Filmic or BT.2390 to Rec.709 or Display P3,
  including P3 EDR, and none for BT.2020 outputs, ACES views, bypass and export. `.off` uses the direct
  conversion. `.custom(GamutCompression)` takes forward compression with the pipeline's behavior version, also for
  display-referred bypass or export; ACES views, inverse compression and scene-referred exports throw. See
  [Display gamut mapping](#display-gamut-mapping).
- **EDR**: the extended-linear outputs carry display cd/m² / `sdrWhite`. The headroom roll-off (`EDRRollOff`) is
  the caller's, after the pipeline, because it follows the live headroom. The presets use `edrSDRWhite()` = BT.2408
  HDR Reference White, 203 cd/m².
- **Apple preview**: pass `Rec709DisplayPolicy.previewPlan(policy: .applePlayback, …)` stages as `displayStages`
  after `.rec709BT1886`.
- **Output and alpha.** Each stage defines its own clipping, and quantization clips to its destination
  range. The video runtime writes source alpha to lane 3. Use `.straight` or `.associatedEmissive` for
  plans with nonlinear stages. See [Alpha](video.md#alpha).

| Preset | Working / grading | View | Rec.709 BT.1886 | Display P3 EDR | Rec.2100 PQ 1000 |
| --- | --- | --- | --- | --- | --- |
| `aces` | ACEScg / ACEScct, RGC on | ACES 2.0 | `Rec709-D65_100nit_in_Rec709-D65_BT1886` | `P3-D65_1000nit_in_Rec2100-D65_ST2084`, / 203 | `P3-D65_1000nit_in_Rec2100-D65_ST2084` |
| `wideGamut` | linear Rec.2020 or DaVinci Wide Gamut (Intermediate) | Prism Filmic | `sdr()` | `hdr(peak: 1000)`, / 203 | `hdr(peak: 1000)` |

**Kernel source.** The fused kernel's source, and so its `PipelineCache` key, holds the plan's stage structure and
the values emitted into MSL: conversion matrices, transfer constants, and LUT sizes and domains. ACES preset values,
CDL values, RGC and display gamut-mapping parameters, Prism Filmic parameters, BT.2390 endpoints, LUT samples and the grading stages' values
(primary corrections, lift/gamma/gain, tone- and hue-curve points) travel in `curves`, so
editing them reuses the cached pipeline and binds new `MetalTables`. Adding or removing a stage, changing a CDL's
style or direction, changing RGC's direction, adding or removing display gamut mapping, changing a primary grade's contrast mode or lift/gamma/gain's mode,
changing which tone or hue curves are present or their point counts, changing hue curves' primaries, or changing an encoding changes the source and
compiles. The uber kernel runs these pipelines while their fused kernel compiles: it compiles each supported analytic
structure once, selects it at run time and reads the values from its own `curves` buffer
([Uber kernel](video.md#uber-kernel)), so both presets, with CDL, grade, `.cube`, CLF and hue-curve looks, render
before their fused kernel is ready. Pipelines with the inverse ACES Output Transform require the fused kernel.
Warm presets with `prepare(_:)` at clip load and keep showing the last ready output while a new source
compiles. For a keyframed edit, build the frame's pipeline and its `MetalProgram`, check `sharesKernel(with:)`
against the next free `MetalTables` slot (for `FusedVideoKernel`, also compare the kernel source or its
`PipelineCache` key), call `update(from:)` on that slot, and dispatch with the cached pipeline; a structural change
needs the matching pipeline and new tables.

`ColorPipelineTests` runs both presets from S-Log3, LogC4 and ICC sRGB (through `SceneBridge`) to the three preset
outputs against the CPU `Double` plan: within 0.5 of a 12-bit code (p99 0.05) and ΔE00 1e-3 (p99 3e-4) for
BT.1886, 0.25 of a 12-bit code for PQ, and 4e-4 relative above 1% of peak for EDR. It runs a 10-bit 4:2:2 S-Log3
frame through `FusedVideoKernel` within the same budgets, checks the other display options and the BT.2390 view
(ΔE00 0.004 from a PQ source, the `Float` PQ decode), that each plan equals its hand-composed stages, that neutral
ramps stay within 1e-6 of neutral, the log range mapping and the kernel-source cases, and freezes `.v1` fixtures
for each preset and output. `GradingPipelineTests` runs both presets with every grade operation (primary grade in
linear light, wheels and tone curves in ACEScct or DaVinci Intermediate, hue curves in linear Rec.2020, a qualified
grade with a primary grade and CDL) to the three outputs against the CPU `Double` plan: the ACES preset within the
budgets above; the wide-gamut preset within 0.5 of a 12-bit code (p99 0.1) and ΔE00 0.01 (p99 5e-4) for BT.1886,
2 codes (p99 0.05) for PQ and 5e-4 relative for EDR, its maxima set by a few far out-of-gamut codes that Prism
Filmic's gamut compression brings near black. It also checks hand composition, value edits that keep the kernel
source, identity grades that equal their encoding route bit for bit, the encoding and behavior rules, and frozen
`.v1` fixtures. These budgets cover the presets' own stages and the tested looks, not every caller look: a steep CLF
Exponent look (mirror and pass-through monCurve) in ACEScct through ACES to BT.1886 reaches 0.61 of a 12-bit code
(p99 0.011), from the fused kernel's `Float` `pow` amplified by the display encode.

### Display gamut mapping

Prism Filmic and BT.2390 render display-linear BT.2020. On a Rec.709 or Display P3 display, the automatic slot
compresses that light into the target gamut with forward Reference Gamut Compression (`GamutCompression`) on
target-linear RGB, in the display conversion's units (cd/m² for absolute output, L / white before an SDR transfer,
L / sdrWhite for EDR). For each channel C, with A = max(R, G, B) and d = (A − C) / |A|, C is unchanged when d ≤ t;
otherwise s = (1 − t) / [1 − ((1 − t) / (l − t))^p]^(1/p), d′ = t + (d − t) / [1 + ((d − t) / s)^p]^(1/p) and
C′ = A − |A|·d′.

`.v1` derives the limits from the primaries. With M the BT.2020-to-target matrix of the two linear encodings
(normalized primary matrices for D65), the limit for channel i is the largest distance 1 − (Mr)ᵢ / max(Mr) over
nonnegative BT.2020 RGB r with R + G + B = 1. Within a region where the same target channel is largest, the
distance is linear-fractional, so its maximum is at a vertex: the three source primaries, or a point on a source
edge where two converted channels are equal (u = (aᵢ − aⱼ) / [(aᵢ − aⱼ) − (bᵢ − bⱼ)] between converted endpoints a
and b, where the differences change sign). The region where all three are equal is neutral and contributes zero
distance. The curve sends d = l to d′ = 1, so BT.2020's gamut boundary lands on the target's. Thresholds are 0.5,
which protects channels within one stop of the maximum, and the power is RGC's 1.2.

| Target | Thresholds R, G, B | Limits R, G, B | Power |
| --- | --- | --- | --- |
| Rec.709 | 0.5, 0.5, 0.5 | 1.593869605336467, 1.087499804636575, 1.116575815217624 | 1.2 |
| Display P3, including EDR | 0.5, 0.5, 0.5 | 1.326553698786510, 1.061822243056535, 1.018217805048530 | 1.2 |

Positive scaling leaves the distance unchanged. A = 0 returns zero, all-negative inputs stay negative, and
mixed-sign inputs outside BT.2020 can keep negative channels. Compression keeps the largest channel, so peaks
follow the view and the display's headroom policy; BT.2390 highlights can still exceed 1 in a Rec.709 channel and
clip at quantization.

`DisplayGamutMappingTests` checks that neutrals and target-linear RGB with min ≥ 0.5 · max return bit for bit,
that BT.2020 primaries and secondaries at 0.01, 1, 18 and 100 cd/m² stay above −2e-7 after mapping, edge sweeps
and saturation ramps, black and negative inputs, kernel-source identity across derived coefficient sets, frozen
`.automatic` and `.off` fixtures, and the Metal kernel against the CPU `Double` plan: Prism Filmic to Rec.709
within 0.1 of a 12-bit code (p99 0.005) and ΔE00 2e-4, to P3 EDR within 3e-5 relative, and BT.2390 to Rec.709
within 0.15 of a code and ΔE00 1.5e-3.
