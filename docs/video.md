# Video color

Scene-referred spaces are `RGBEncoding` values with `reference: .scene`. Video-to-video color conversions
use the analytic path in `PrismColorCore`. ICC assets enter through [SceneBridge](#icc-assets-in-scene-linear-working-spaces).
`PrismColorVideo` owns the Apple video and display framework integrations, and `PrismColorMetal` owns the GPU kernels.

## Behavior version

Existing entry points use `VideoBehaviorVersion.v1`. Its cases stay fixed so a client that
switches exhaustively over the enum can still compile. The original `UberKernel` function
references also keep their argument lists.

For new projects, `VideoMath.v2` corrects full-range MSB-packed RGB, HSL saturation near black,
narrow CLF domains and NaN propagation in sampled Metal curves. `VideoMath.v1` uses the released
math. Keep one selection per project. Save its `rawValue` and handle an unknown value explicitly
when restoring it with `VideoMath(rawValue:)`. Use v1 for projects with no stored selection.

For example, given a CLF process list, a source descriptor and matching planes, use the same
selection for CPU source decoding, plan construction and both Metal paths.

```swift
let math = VideoMath.v2
let fetch = try math.sourceFetch(descriptor: descriptor, planes: planes)
let plan = try math.transformPlan(for: list)
let fused = try math.fusedKernel(descriptor: descriptor, plan: plan, alpha: .straight)
if math.supportsUber(descriptor, plan: plan) {
    let fallback = try math.encodeUber(source: descriptor, plan: plan)
    // Pass fallback to the loaded uber kernel's makeBindings(_:).
}
```

Use `math.signalStages(for:)` for separate signal decoding, `math.gradingConversion(.hsl)` for
direct conversion and `math.qualifier(space: .hsl, …)` for a matte. These choices are baked
into the stages. Selecting v2 on a kernel alone cannot change a plan built with v1. A fetch,
conversion or qualifier reports the selection through `math`. Its original `behavior` property
identifies the base operations shared by both selections. `ColorPipeline` still checks the base
behavior of its grading, keying, spill suppression and broadcast legalization stages.

`VideoContractAuditTests` (`PrismColorCatalogTests`) compares explicit `behavior: .v1` calls with their
defaults in Core, Apple and Catalog, checks stored versions and the set of cases, and freezes transfer,
HLG OOTF and signal-math results bit for bit. Fixed definitions include `TransferFunction` evaluation
(including `.log`), `HLGDisplay.display(_:peak:gamma:)` and `HLGDisplay.scene(_:peak:gamma:)`, the Metal fetch source
and the existing uber stage IDs. Direct `LogCurve` calls and
`HLGDisplay.systemGamma(peak:behavior:)` accept the version.

## Accuracy budgets

Every video test states its budget in the unit that fits its domain and justifies the number with measured
values in a comment:

| Domain | Unit |
| --- | --- |
| Encoded signals (log, PQ, HLG, Y′CbCr) | Maximum absolute error in code values at the target bit depth |
| Scene-linear and absolute-luminance values | Relative error above a stated floor, absolute error below it |
| Display-referred SDR output | ΔE00 p99 and maximum, as the ICC display tests do |
| Round trips | Maximum absolute error in the starting domain |

GPU budgets assume the video compile options ([GPU runtime](#gpu-runtime)).

## Chromatic adaptation

`RGBEncoding` defaults to Bradford. Pass `adaptation: .cat02` or `.cat16` to request full adaptation
between the source and destination whites in `EncodingConversion`. CAT16 takes precedence over CAT02,
and either takes precedence over Bradford. The same rule applies in both directions, so reversing
the conversion uses the same transform. When either endpoint requests CAT02 or CAT16 and both share a
white, the conversion applies only the change of primaries, if any, and the usual range, transfer
and luminance-unit math. ACES2065-1 and ACEScg share `Chromaticity.acesWhite` (x = 0.32168,
y = 0.33767). `Chromaticity.dciWhite` is the reference cinema projector white (x = 0.3140, y = 0.3510).

Two default Bradford endpoints compose their existing D50 matrices. Gray uses a D50 neutral axis.
An RGB-to-gray or gray-to-RGB conversion with a CAT02 or CAT16 encoding adapts between that axis and
the RGB white using the selected CAT. The public RGB `toD50` and `fromD50` matrices use Bradford
for ICC profile writing regardless of the analytic conversion choice.

`PrismColorCore/Colorimetry.swift` defines the whites and CAT matrices.
`PrismColorCore/Encoding.swift` selects the transform and builds the matrix shared by the CPU and Metal plan.

## Log curves

`LogCurve` holds the published camera and grading log encodings. `decode` maps a code value to scene-linear
light and `encode` is its inverse; `metalExpression` emits the same equations as MSL. The code value is the
full-range normalized signal the owner's document defines (code / (2^bits − 1)); narrow-range mapping
belongs to the signal stages. Scene-linear light has 0.18 at mid gray unless the curve's entry below says
otherwise. Neither side is clamped. `GrayEncoding` accepts a `.log` transfer only with `reference: .scene` and a
relative reference white. `TransferFunction.log(_:)` carries a `LogCurve` wherever an encoding takes a
transfer function, and evaluates it with `VideoBehaviorVersion.v1`.

| Curve | Source document | Linear domain | Notes |
| --- | --- | --- | --- |
| `.sLog3` | Sony, Technical Summary for S-Gamut3.Cine/S-Log3 and S-Gamut3/S-Log3, Appendix "S-Log3 Formula" | Scene linear reflection: 0.18 gray, 0.9 white | 10-bit full range (code / 1023). Below 0.01125 the curve is a straight line through 95 / 1023 at zero. |
| `.logC3(_:)` | ARRI, ALEXA Log C Curve – Usage in VFX (revision 09-Mar-17), Appendix | Exposure value: 0.18 gray, 1.0 for a perfect white card | Uses the exposure-value parameter table, not the sensor-signal one. `LogC3ExposureIndex` accepts EI 160, 200, 250, 320, 400, 500, 640, 800, 1000, 1280 and 1600, the indices the table lists. ARRI states that EI above 1600 cannot be expressed in the formula. At EI 1600 sensor saturation encodes just above 1.0, where the camera clips; the curve does not clip. |
| `.logC4` | ARRI LogC4 Logarithmic Color Space Specification (23 January 2025), section 4.1 | Relative scene linear: 0.18 gray | One curve for every exposure index. Below the threshold t (code 0) the curve is linear with inverse slope s. |
| `.acesCCT` | Academy S-2016-001, ACEScct (docs.acescentral.com), Equations 1 and 3 | Linear AP1: 0.18 gray | The curve only. The AP0 ↔ AP1 matrix belongs to the encoding. Linear at and below 0.0078125, which encodes to 0.155251141552511. |
| `.davinciIntermediate` | Blackmagic Design, DaVinci Resolve 17 Wide Gamut Intermediate (version 1.1, August 2021) | Relative scene linear: 0.18 gray, 100.0 at code 1.0 | Linear at and below DI_LIN_CUT, with slope DI_M. |

### Broadcast and mirrorless curves

| Curve | Source document | Linear domain | Notes |
| --- | --- | --- | --- |
| RED Log3G10 | [REDWideGamutRGB and Log3G10, 915-0187 Rev C, pp. 4–5](https://docs.red.com/955-0187/PDF/915-0187%20Rev-C%20%20%20RED%20OPS%2C%20White%20Paper%20on%20REDWideGamutRGB%20and%20Log3G10.pdf) | Scene-linear light, 0.18 gray | RED IPP2 curve with a linear toe below −0.01. Code 1 is about 184.32 in linear light. |
| Canon Log 2 | [Canon Log Gamma Curves, Nov 2018, Appendix [2] and [4]](https://www.usa.canon.com/content/dam/canon-assets/white-papers/pro/white-paper-canon-log-gamma-curves.pdf) | Reflectance, 0.18 gray | Uses the revised Full % equations. Multiply the paper's scene-linear input by 0.9 to obtain reflectance. The log branch reflects about the black code. |
| Canon Log 3 | [Canon Log Gamma Curves, Nov 2018, Appendix [3] and [4]](https://www.usa.canon.com/content/dam/canon-assets/white-papers/pro/white-paper-canon-log-gamma-curves.pdf) | Reflectance, 0.18 gray | Multiply the paper's scene-linear input by 0.9 to obtain reflectance. The linear segment spans −0.0126 through 0.0126 reflectance. |
| Blackmagic Film Gen 5 | [Blackmagic Generation 5 Color Science Technical Reference, May 2021, pp. 2–3](https://drive.google.com/file/d/1FF5WO2nvI9GEWb4_EntrBoV9ZIuFToZd/view) | Scene-linear light, 0.18 gray | Extends linearly below 0.005. The API uses the normalized Film column of the mapping table. |
| Fujifilm F-Log | [F-Log Data Sheet v1.2, §2](https://dl.fujifilm-x.com/technical-data/F-Log_DataSheet_E_Ver.1.2.pdf) | Reflectance, 0.18 gray | Uses the published cuts. Encoding steps down by about 0.103 of a 10-bit code at the join. |
| Fujifilm F-Log2 | [F-Log2 Data Sheet v1.1, §2](https://dl.fujifilm-x.com/technical-data/F-Log2_DataSheet_E_Ver.1.1.pdf) | Reflectance, 0.18 gray | F-Log2C uses the same curve with different primaries. The rounded coefficients give a small downward step on encoding. |
| Nikon N-Log | [N-Log Specification Document v1.0.0, §2](https://download.nikonimglib.com/archive3/hDCmK00m9JDI03RPruD74xpoU905/N-Log_Specification_%28En%2901.pdf) | Reflectance, 0.18 gray | The real cube root extends below −0.0075. The published encode and decode cuts differ slightly, and decoding steps down by about 0.00030 reflectance at code 452. |
| DJI D-Log | [D-Log and D-Gamut of DJI Cinema Color System, Zenmuse X9, rev. 1.0, pp. 3–4](https://dl.djicdn.com/downloads/DJI_Ronin_4D/X9_D_Log_D_Gamut_Whitepaper_I.pdf) | Reflectance, 0.18 gray | Zenmuse X9 6K and 8K native-EI equations, including the rounded inverse. The linear branch extends below black. |

The published coefficients and cuts can introduce small steps at branch joins and limit round-trip accuracy
near them. Camera-specific exposure-index scaling and clipping sit outside these curve equations.

## Scene-referred catalog spaces

`PrismColorCatalog` defines ACES, DaVinci, ARRI, linear ITU and SMPTE working spaces, and camera log spaces,
as typed `VideoDefinition`s whose `RGBEncoding` has `reference: .scene`, relative scene light with diffuse
white at 1.0 and full-range codes ([Catalog](catalog.md#scene-referred-spaces) lists them and their sources).
Convert between them with `EncodingConversion`. ACES and ARRI spaces request CAT02, which applies
between different whites unless the other endpoint requests CAT16. With either opt-in CAT and one
shared white, the linear gamut step uses the native primary matrices. Each catalog log space uses
its owner's curve through `TransferFunction.log(_:)`, with `.vLog` for Panasonic V-Log.
Both forms require `GrayEncoding` with `reference: .scene` and a relative reference white.
For V-Log at unit scene white, use `try GrayEncoding(transfer: .vLog, reference: .scene)`.
`profileCapability(_:mode:format:operation:)` gives their decisions per sample format.

## CICP and video signal description

`CICPColorPrimaries`, `CICPTransferCharacteristics` and `CICPMatrixCoefficients` (`CICP.swift`) hold ITU-T
H.273 code points and keep any raw value; the named values follow H.273 V4 (07/2024) Tables 2 to 4.
`VideoSignalRange` is H.273's `VideoFullRangeFlag` and `ChromaLocation` its Table 8 types 0 to 5.
`VideoSignalDescription` carries the code points with range (default `.narrow`), optional chroma location
and optional gamma level.
Primaries value 22 is `p22`, CoreVideo's name for it; EBU Tech. 3213-E primaries are value 5, `bt601_625`.

`VideoSignalDescription(iccCICP:)` and `iccCICP` map to and from `ICCProfile.cicp`, the ICC.1:2022 `cicpType`
bytes (primaries, transfer, matrix, full-range flag). A flag other than 0 or 1 throws. The tag has no chroma
location or gamma level. `ICCProfile.videoSignalDescription()` reads a profile's tag directly and returns nil if it is absent.

`VideoSignalDescription.rgbEncoding(behavior:)` (`CICPEncoding.swift`) is the one mapping from code points to the
`RGBEncoding` of the straight R′G′B′ the fetch and `signalStages()` deliver. Primaries 1, 5, 6, 7 (the same values
as 6), 9, 11 (P3, DCI white) and 12 follow H.273 Table 2, with Bradford adaptation. Transfers 1, 6 and 14 are
`.bt709`, 15 `.bt2020TwelveBit`, 8 `.gamma(1)` and 18 `.hlg`, all on relative scene light; 13 is `.sRGB` on relative
display light; 16 is `.pq` on absolute display light with reference white 100 cd/m², the catalog's unsuffixed PQ.
Transfer 2 with a finite positive gamma level is that power on display light; a specified transfer ignores the
gamma level. Matrices 0, 1, 5, 6, 9 and 10 are accepted. Every other code point returns nil. Range is decoded by
the signal stages. `ColorPipeline.Source.video(_:logCodes:behavior:)` uses it to derive a video source's encoding.
`VideoContractAuditTests` checks it against the catalog's video, working and linear scene entries.

HDR static metadata are value types whose stored fields are the payload's integer codes, so a blob
round-trips byte for byte:

| Type | Standard | Payload (`coreVideoData`) | Units |
| --- | --- | --- | --- |
| `MasteringDisplayColorVolume` | SMPTE ST 2086, as H.265 D.2.28 / D.3.28 | 24 bytes big-endian: three primaries (x, y u16, payload order green, blue, red), white (x, y u16), max and min luminance (u32) | Chromaticity 0.00002, luminance 0.0001 cd/m² |
| `ContentLightLevel` | CTA-861.3, as H.265 D.2.35 / D.3.35 | 4 bytes big-endian: MaxCLL u16, MaxFALL u16 | cd/m², 0 = no bound |

Parsing checks the exact length before reading and throws `VideoMetadataError.invalidLength` otherwise. It
accepts every code, because H.265 gives codes outside its stated ranges the meaning "unknown"
(CTA-861-G writes 0). `MasteringDisplayColorVolume.validateSpecifiedRanges()` accepts x codes 5…37,000,
y codes 5…42,000, maximum-luminance codes 50,000…100,000,000 and minimum-luminance codes 1…50,000,
and rejects the pair where both luminances equal 50,000. The initializers that take chromaticities and
cd/m² round to the nearest code before checking those ranges. `VideoColorMetadata` bundles a signal
description with optional MDCV and CLL.

## CoreVideo and AVFoundation metadata

`VideoColorBridge` (`PrismColorVideo/CVPixelBufferColor.swift`) reads and writes `VideoColorMetadata`:

| Where | Read | Write |
| --- | --- | --- |
| `CVImageBuffer` attachments | `metadata(of:)` | `setMetadata(_:on:)`, mode `.shouldPropagate` |
| `CMFormatDescription` extensions | `metadata(of:)` | `formatDescriptionExtensions(for:codecType:)`, `makeFormatDescription(codecType:width:height:metadata:additionalExtensions:)`, `makeFormatDescription(for:)` |
| `AVAssetWriterInput` output settings | `metadata(fromWriterSettings:range:)` | `applyWriterSettings(_:to:)`, `colorProperties(for:)`, `compressionProperties(for:)` |

- **Code points** travel as CoreVideo strings from `CVColorPrimariesGetStringForIntegerCodePoint` and its
  siblings. A write converts the string back and accepts it only when it reads as the same code point.
  CoreVideo stores transfer 6, 14 and 15 as `ITU_R_709_2`, which reads back as 1; H.273 Table 3 calls those
  values functionally the same. CoreVideo has no string for value 0, so primaries or transfer 0 and matrix
  `.identity` on a Y'CbCr format throw `unsupportedCodePoint`. Unspecified (2) removes the attachment. On
  reads, a string CoreVideo does not recognize, `DV420` chroma siting and a log transfer identifier (Apple
  Log) throw `unrecognizedValue`.
- **Reusing extensions** with `makeFormatDescription` replaces the color fields and range with the
  supplied metadata. An absent field clears its previous value, including gamma, chroma location,
  mastering display and content light levels. Both log transfer keys are removed. Unrelated extensions
  such as `FormatName` are preserved.
- **Range** comes from the pixel format's `kCVPixelFormatComponentRange`. Writing a description whose range
  differs throws `rangeMismatch`. A format description whose subtype is not a pixel format takes the range
  from `FullRangeVideo`, narrow when absent; a `FullRangeVideo` that contradicts the pixel format throws.
- **Matrix on RGB formats**: the matrix attachment is absent for `.identity` and an absent one reads as
  `.identity`. Writing `.unspecified` to an RGB format throws, since it would read back as identity.
- **Gamma level**: with transfer `.unspecified`, the transfer attachment is `UseGamma` beside the gamma level,
  the form `CVImageBufferCreateColorSpaceFromAttachments` reads. Gamma must be finite and positive.
- **Chroma location** goes to both field keys; a bottom field location that differs from the top throws
  `fieldChromaLocationsDiffer`.
- **MDCV and CLL** use `kCVImageBufferMasteringDisplayColorVolumeKey` and `kCVImageBufferContentLightLevelInfoKey`
  (the same strings as the CoreMedia extensions), and VideoToolbox's compression property keys inside
  `AVVideoCompressionPropertiesKey`.
- **AVFoundation**: `AVVideoColorPropertiesKey` needs all three code points from AVVideoSettings.h's lists; others
  throw. The settings carry no range and no chroma location, which travel on the appended pixel buffers;
  `applyWriterSettings` throws for a chroma location. It keeps the caller's other compression properties.
- `setMetadata` validates every value before changing any attachment, replaces every key it owns, and leaves
  `kCVImageBufferCGColorSpaceKey` and `kCVImageBufferICCProfileKey` as they are.

`CVPixelBufferColorTests` checks metadata on CoreVideo buffers, CoreMedia descriptions and writer settings,
including attachment strings and MDCV and CLL bytes.

## Y'CbCr, range and storage packing

`YCbCr` selects BT.601 (525 or 625), BT.709 or BT.2020 non-constant luminance by
`CICPMatrixCoefficients`. Its Double references and `.matrix` stages share the matrix derived from
the published luma weights. Samples are straight triplets in R'G'B' or Y'CbCr order. Range-decoded
Y' has nominal black at 0 and white at 1. Cb and Cr are centered at 0 and nominally span −0.5 to 0.5.

`VideoRangeTransform` decodes narrow and full range from normalized native reads at 8, 10, 12 and
16 bits. A native read is code divided by the maximum code. A 10- or 12-bit MSB-packed 16-bit UNORM
read is the shifted code divided by 65535. CoreVideo's 10-bit bi-planar formats specify this packing
in `CVPixelBuffer.h`. Apple's [TN2162](https://developer.apple.com/library/archive/technotes/tn2162/_index.html)
specifies it for interleaved `v216` at 12 bits. Use `.normalizedFloat` with `.full` for floats in
signal units. For integer depth `n`, decode subtracts the pedestal and divides by the excursion.
With `f = 2^(n − 8)`, narrow range uses pedestals `(16, 128, 128)·f` and excursions `(219, 224, 224)·f`.
Full range uses `(0, 2^(n − 1), 2^(n − 1))` and excursions `2^n − 1` on all three components.
Range decode preserves below-black and above-white codes. `encode` returns a continuous storage
coordinate. `quantize` rounds ties away from zero and bounds finite results to unpacked integer
container codes. It rejects nonfinite codes and float packing. `YCbCr.decodeStage(range:)` combines packing, range and the inverse
matrix in one stage for reads that still carry storage scaling.

`BT2020ConstantLuminance` uses the smooth OETF and sign-dependent chroma excursions in BT.2020-2
Table 4. Its Double reference forms luma from linear light and returns encoded RGB on decode.
`TransformStage.constantLuminance(inverse:)` runs the same equations in a plan: forward takes straight
R'G'B' to range-decoded Y'cCbcCrc, inverse returns R'G'B'. CPU `Float` and Metal evaluate them from one
generic source whose `Double` form equals `encode` and `decode` bit for bit; on the device it stays within
0.01 of a 12-bit code value of the `Double` reference (`VideoUniformsTests`).
`ICtCp` uses BT.2100-3 Table 7 with BT.2020 display-linear RGB in cd/m² for PQ and relative scene-linear
RGB for HLG. Its stages apply the LMS matrix, the corresponding transfer function on each channel,
and the ICtCp matrix. Decode applies their inverses in reverse order. Apply integer range separately
to the I, Ct, Cp triplet. Each transform selects its numerical behavior at initialization.

`ChromaLocation.lumaOffset(for:behavior:)` returns the chroma origin relative to the luma origin in
luma texels, with positive x right and positive y down. The 4:2:0 frame grid uses H.273 v4 Table 8 and
Figures 10–11. For an explicitly sited 4:2:2 frame the horizontal offset carries through and the
vertical offset is zero. Use `.left` for nominal co-sited 4:2:2 as in H.266 v3 Figure 2.

## Video sources

`VideoSourceDescriptor` (`PrismColorCore/VideoSource.swift`) says what a decoded frame holds, independent of
CoreVideo: the pixel format code (metadata only), frame size, `VideoPlaneLayout` (bi-planar Y'CbCr,
interleaved A Y' Cb Cr, interleaved RGBA, or packed 4:2:2 Y'CbCr), `VideoChromaSampling` (4:4:4, 4:2:2, 4:2:0), the
`SamplePacking` of each stored color component, the `VideoSignalDescription` (CICP, range, matrix,
chroma siting) and whether alpha is present. Its initializer rejects frames larger than 16,384 texels per
side, alpha on bi-planar layouts, subsampled interleaved layouts, RGB with a Y'CbCr matrix, Y'CbCr with the
identity matrix, packed layouts other than 4:2:2 with `.native(bits: 16)`, no alpha and a supported Y'CbCr matrix,
and packing and range pairs `VideoRangeTransform` does not accept. `planes` gives each
plane's size, rounding subsampled chroma up for odd dimensions.

A packed 4:2:2 plane is CoreVideo's `kCVPixelFormatType_422YpCbCr16` (`v216`, macOS SDK
`CoreVideo/CVPixelBuffer.h`): little-endian 16-bit words Cb, Y'0, Cr, Y'1 for each pair of pixels, with 10-,
12- and 14-bit codes left-justified (vImage `Conversion.h`;
[Apple TN2162](https://developer.apple.com/library/archive/technotes/tn2162/_index.html)). Narrow-range
pedestals and excursions scale by the same power of two as the codes, so `.native(bits: 16)` decodes every
depth. The plane has ⌈width / 2⌉ texels per row; at an odd width the final Y'1 is unused. The fetch returns
(Y', Cb, Cr, 1) with the same sited chroma interpolation as bi-planar 4:2:2, bit for bit on the CPU and GPU. `chromaOffset()` gives the chroma origin in
luma texels from the description's location, `.left` when absent, and zero for 4:4:4.

A source fetch reads the planes and delivers range-coded Y'CbCr or R'G'B' at full resolution with alpha in
the fourth lane (1 without alpha). `signalStages()` gives the plan stages that follow it: one
`YCbCr.decodeStage(range:)` matrix for non-constant luminance, a range matrix and
`.constantLuminance(inverse: true)` for BT.2020 constant luminance, nothing for full-range RGB with native
or float packing, and a range matrix for MSB-packed RGB. For full-range MSB-packed RGB, `.v2` multiplies
each normalized color read by 65535 / ((2ⁿ − 1) · 2¹⁶⁻ⁿ) at n = 10 or 12, leaving alpha alone. The
`.v1` matrix also subtracts the chroma pedestal from green and blue. Narrow-range RGB and other matrices throw.

### CPU reference source fetch

`VideoSourceFetch` (`PrismColorCore/ChromaSampling.swift`) is the `Double` reference for reading a frame's
planes from host memory (`VideoSourcePlane` over `VideoPlaneStorage`) with the lane contract of
`prismFetchSource`. The Metal fetch matches it.

- **Reads** match Metal texture reads: `.uInt8` is code / 255; `.uInt16` is word / 65535, including 10- and
  12-bit MSB-packed words, whose packing `signalStages()` corrects; `.float16` and `.float32` are unclamped;
  `.argb2101010LEPacked` unpacks `l10r` words as Metal `bgr10a2Unorm` does: R = bits 20–29, G = bits 10–19,
  B = bits 0–9 (each / 1023) and A = bits 30–31 / 3.
- **Validation** before any read: each plane's size within `maximumDimension`, 1 to 4 components (4 for
  packed words), `stride ≥ width × elementsPerTexel` and an overflow-checked minimum element count; the fetch
  checks plane count and sizes against `descriptor.planes` and the element type against the layout and
  packing, throwing `VideoSourceFetchError`.
- **Lanes**: bi-planar gives (Y′, Cb, Cr, 1); A Y′ Cb Cr gives (Y′, Cb, Cr, A); RGBA gives (R, G, B, A); alpha
  is 1 when the descriptor has none.
- **Chroma upsampling, `.v1`**: 4:4:4 reads chroma at the luma texel. For 4:2:2, `s = (2, 1)`; for 4:2:0,
  `s = (2, 2)`. With `o = descriptor.chromaOffset()`, chroma texel `(i, j)` is centered at luma
  `(o.x + s.x·i, o.y + s.y·j)`. For luma texel `(x, y)`: `u = (x − o.x) / s.x`, `v = (y − o.y) / s.y`,
  `i0 = floor(u)`, `j0 = floor(v)`, `fx = u − i0`, `fy = v − j0`; indices `i0`, `i0 + 1` clamp to
  `[0, chromaWidth − 1]` and `j0`, `j0 + 1` to `[0, chromaHeight − 1]`. Then
  `top = fx == 0 ? c00 : c00 + fx·(c10 − c00)`; if `fy == 0` the result is `top`; otherwise
  `bottom = fx == 0 ? c01 : c01 + fx·(c11 − c01)` and the result is `top + fy·(bottom − top)`. Skipping
  zero-weight taps keeps flat fields bit-exact and keeps 4:2:2 from reading the next row, so a NaN or
  infinity there never leaks in.
- `fetchRGB()` and `fetchRGB(x:y:)` add `signalStages()` through `TransformPlan.referenceEvaluate` for
  straight R′G′B′ with alpha in lane 3.

`ChromaSamplingTests` checks siting for every chroma location in 4:2:2 and 4:2:0, flat fields at odd sizes,
every read type, malformed planes, and freezes two complete frames (a 5×3 4:2:0 10-bit and a 5×2 4:2:2 8-bit).

### Metal texture cache bridge

`MetalVideoBridge` (`PrismColorVideo/MetalVideoBridge.swift`) wraps a `CVMetalTextureCache` for one
`MTLDevice` and maps decoded `CVPixelBuffer`s to zero-copy `MTLTexture` planes paired with a
`VideoSourceDescriptor`. Cache lookups and `flush()` are serialized, so one bridge serves every thread.

`makeFrame(from:signal:)` returns a `MetalVideoFrame` holding `descriptor`, `textures` (`plane0` and, for
bi-planar formats, `plane1`) and the `VideoColorMetadata` read from the buffer's attachments (nil when the
caller passes `signal`). Keep the frame until every command buffer that reads its textures completes: it holds
the `CVMetalTexture`s and the pixel buffer, so the IOSurface is not recycled, even across `flush()`.

Before creating any texture the bridge checks that the pixel format is in `supportedPixelFormats` (others
throw `unsupportedPixelFormat` naming the four-character code), that width and height are within
`1...VideoSourceDescriptor.maximumDimension`, that the buffer is IOSurface-backed and Metal compatible, and
that the plane count and each plane's size match `descriptor.planes`. Without `signal`, color comes from
`VideoColorBridge.metadata(of:)`. A Y′CbCr buffer without a matrix attachment, or an RGB buffer missing
all three of primaries, transfer and gamma level, throws `missingColorAttachments`. For RGB, the
bridge uses the identity matrix in the descriptor even if the attachments report an inherited Y′CbCr
matrix. Pass an explicit `VideoSignalDescription` for untagged or log-tagged streams, with the pixel
format's range and the identity matrix for RGB.

| FourCC | Planes | Metal format(s) | Layout | Chroma | Packing | Range | Alpha |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `420v` / `420f` | 2 | `r8Unorm`, `rg8Unorm` | `.biPlanarYCbCr` | `.yuv420` | `.native(bits: 8)` | narrow / full | no |
| `422v` / `422f` | 2 | `r8Unorm`, `rg8Unorm` | `.biPlanarYCbCr` | `.yuv422` | `.native(bits: 8)` | narrow / full | no |
| `444v` / `444f` | 2 | `r8Unorm`, `rg8Unorm` | `.biPlanarYCbCr` | `.yuv444` | `.native(bits: 8)` | narrow / full | no |
| `x420` / `xf20` | 2 | `r16Unorm`, `rg16Unorm` | `.biPlanarYCbCr` | `.yuv420` | `.msbPacked(bits: 10)` | narrow / full | no |
| `x422` / `xf22` | 2 | `r16Unorm`, `rg16Unorm` | `.biPlanarYCbCr` | `.yuv422` | `.msbPacked(bits: 10)` | narrow / full | no |
| `x444` / `xf44` | 2 | `r16Unorm`, `rg16Unorm` | `.biPlanarYCbCr` | `.yuv444` | `.msbPacked(bits: 10)` | narrow / full | no |
| `y416` | 1 | `rgba16Unorm` | `.interleavedAYCbCr` | `.yuv444` | `.native(bits: 16)` | narrow | yes |
| `v216` | 1 | `rgba16Unorm` | `.packedYCbCr422` | `.yuv422` | `.native(bits: 16)` | narrow | no |
| `RGhA` | 1 | `rgba16Float` | `.interleavedRGBA` | `.yuv444` | `.normalizedFloat` | full | yes |
| `RGfA` | 1 | `rgba32Float` | `.interleavedRGBA` | `.yuv444` | `.normalizedFloat` | full | yes |
| `l10r` | 1 | `bgr10a2Unorm` | `.interleavedRGBA` | `.yuv444` | `.native(bits: 10)` | full | yes |

`MetalVideoBridgeTests` reads each supported format back on the GPU with `VideoSourceKernel.fetchSource`
at even and odd sizes and checks `l10r` bit order against `VTPixelTransferSession`. See
[Codec qualification](#codec-qualification) for decoder formats and round trips.

## Alpha

Color conversions take straight samples. `AlphaPolicy` on the video runtime is the only way associated
(premultiplied) samples enter:

| Policy | Requires | Behavior |
| --- | --- | --- |
| `.straight` | — | Color is straight; alpha passes beside it unchanged |
| `.associatedLinear` | `.channels` and zero-offset `.matrix` stages only | The plan runs directly on associated RGB, which is exact and keeps emissive pixels (RGB > 0, A = 0) |
| `.associatedEmissive(threshold:)` | Threshold in [0, 1), 0 by default | Where alpha exceeds the threshold: unassociate, run the plan, reassociate. At or below it: run the plan on RGB as light with full coverage and do not multiply by alpha |

`AlphaPolicy.validate(_:)` requires at least three input and output lanes for both associated
policies. The CPU and GPU compare alpha to the threshold in `Float`. Alpha is returned unchanged.

A video kernel's `VideoMatteOutput` selects what it writes to alpha. `.sourceAlpha` (the default) writes the
source alpha a unchanged. `.replace`, `.multiply` and `.screen` combine a with the color plan's matte m, lane 3
after the plan: with m̂ = clamp(m, 0, 1) they write clamp(f, 0, 1) for f = m̂, a·m̂ and a + m̂ − a·m̂; the clamps
send NaN to 0. `VideoMatteOutput.validate(_:)` requires a plan stage that writes a matte (`.chromaKey`, or
`.qualifiedGrade` with `exportsMatte`) and, after the last such stage, only stages that keep lane 3: matrices,
curves on color channels, the HLG and constant-luminance stages, the clamps and analytic stages. `.channels` and
ICC table, Lab and ink stages throw there. Under `.straight` the color is unchanged and stays straight beside the
written alpha. Under `.associatedEmissive`, where a exceeds the threshold the plan runs on color unassociated by a
and the result is reassociated by the written alpha, so color and alpha form an associated pair; at or below the
threshold the color is the plan's result as light, multiplied by neither alpha, so a keyed-out emissive pixel
keeps its light. `.associatedLinear` admits no matte stage, so only `.sourceAlpha` runs with it.

## GPU runtime

Video kernels compile with `VideoUniforms.compileOptions()`: `mathMode = .safe` and
`mathFloatingPointFunctions = .fast`. Safe math keeps IEEE behavior for infinities, NaN and denormals, which
scene-linear values, log curves below black and the emissive alpha branch depend on. Fast functions run the fused kernel about three times as fast as precise functions in the 4K 10-bit
4:2:0 PQ → Rec.709 measurement. `videoTransfersOnDevice` checks each transfer family against its CPU
`Double` reference, including LogC3 at EI 160, 800 and 1600. Decode error is divided by the greater
of the decoded magnitude and 1% of the light at code 1. The resulting bound is 5e-6, and the encode
bound is 0.002 of a 12-bit code. ST 2084 PQ uses bounds of 2e-4 and 0.1 code due to `Float` cancellation
near white. GPU budgets assume these options. `MetalResources` defaults to Metal's compile options,
including for the [ICC display kernels](architecture.md#plans-and-metal).

`VideoUniforms` (`PrismColorMetal/VideoUniforms.swift`) holds the run-time parameters video kernels read
from one `setBytes` buffer of 2,096 bytes, mirrored in MSL by `VideoUniforms.mslSource`:

| Field | Offset | Contents |
| --- | --- | --- |
| `source` (`VideoSourceUniforms`, 32 bytes) | 0 | Layout (0 bi-planar, 1 A Y' Cb Cr, 2 RGBA, 3 packed 4:2:2 Y'CbCr), chroma (0 4:4:4, 1 4:2:2, 2 4:2:0), alpha flag, uber-kernel signal stage count, chroma offset in luma texels (`float2`), frame size (`uint2`) |
| `stageCount`, `alphaMode`, `alphaThreshold`, `outputs` | 32–47 | Uber-kernel stage count; alpha mode 0 straight, 1 associated linear, 2 associated emissive; emissive threshold; plan output count |
| `stages` (32 × `VideoUniformStage`, 64 bytes each) | 48 | Kind, channel, function and flags (`uint`), then three `float4` rows for a matrix or a stage's parameters |

`VideoSourceUniforms(_:behavior:)` fills the source fields from a `VideoSourceDescriptor` and
`VideoUniforms(source:alpha:)` the alpha fields from an `AlphaPolicy`. `VideoUniformsTests` writes every
field on the CPU and reads it back on the GPU. `VideoSourceKernel.fetchSource` declares the fetch function
every video kernel calls:
`float4 prismFetchSource(texture2d<float, access::read> plane0, texture2d<float, access::read> plane1,
constant PrismVideoSource& source, uint2 position)`.

Fused and uber kernels bind `plane0` and `plane1` at textures 0 and 1, a writable `output` at texture 3,
`curves` at buffer 0 and `PrismVideoUniforms` at buffer 1. The fused kernel binds the plan's table at
texture 2. The uber dispatch leaves slot 2 empty and binds its 12-byte parameters at buffer 2. One thread per
luma texel fetches the sample, runs its signal stages, applies `prismAlphaIn` (`VideoSourceKernel.alphaSource`),
runs the color plan, applies `prismAlphaOut` (or, for a matte mode, combines the plan's lane 3 with the source
alpha) and writes the first three plan lanes and alpha. The signal stages
include a nonlinear inverse for BT.2020 constant luminance. The alpha policy applies to the color
plan and starts with the R′G′B′ produced by signal decoding.

### Metal source fetch and fused video kernel

`VideoSourceKernel.fetchSource` (`PrismColorMetal/VideoSourceKernel.swift`) is the Metal port of
`VideoSourceFetch` at `.v1`: the same lanes, planes read with `read()` and no sampler, and the same sited
bilinear chroma with clamp-to-edge indices into the chroma plane's own size and zero-weight taps skipped, in
`Float`. Chroma offsets are multiples of ½ and frame coordinates stay below 2²⁴, so the weights are exact and
both implementations take the same branches.

`FusedVideoKernel(descriptor:plan:alpha:matte:behavior:)` generates one kernel, `prismFusedVideo`, with the
video kernel bindings and order: fetch, the descriptor's signal stages, `prismAlphaIn`, the color plan
(`MetalProgram.function(named:)`), then `prismAlphaOut` for `.sourceAlpha`, or for a matte mode the combine of
the plan's lane 3 with the source alpha ([Alpha](#alpha)), then write. The matte mode is part of the source; key
and qualifier values are not. The plan takes straight R′G′B′ (three inputs) and
returns three or four lanes; `AlphaPolicy.validate(_:)` applies to it. Bind the frame's planes at textures 0
and 1 (plane 0 again for single-plane layouts), `MetalTables(kernel.program, device:)` at buffer 0 and
texture 2, `kernel.uniforms` at buffer 1 and an `rgba16Float` or `rgba32Float` output at texture 3, and
dispatch one thread per luma texel. An `rgba16Float` output stores values beyond ±65,504 as ±65,504.
`request(device:)` compiles it through `PipelineCache` with `VideoUniforms.compileOptions()`.

The source holds the color plan and the signal stages (packing, range and matrix) as constants; layout,
chroma sampling, siting, alpha flag, frame size and alpha policy come from the uniforms, so frames that differ
only in those share one pipeline.

`VideoSourceKernelTests` checks the fetch against `VideoSourceFetch` on every bridge format, chroma location
and odd and even sizes: within one `Float` ulp of a code for plain reads, four for interpolated chroma, and
exact for float formats. It checks the fused kernel against CPU `Double` for 10-bit PQ (2e-4 relative up to
10,000 cd/m², limited by the `Float` PQ decode near white), S-Log3 and HLG (1e-5) and BT.2020 constant
luminance (3e-5), that emissive pixels survive both associated policies, that cached and directly compiled
pipelines give identical bits, and freezes one source digest and its output. `MatteOutputTests` compares each
matte mode with `VideoMatteOutput.referenceEvaluate` for a keyer-plus-spill plan and an exported-matte qualified
grade on RGBA float and 4:4:4 Y′CbCr sources, under straight and associated-emissive alpha: written alpha within
the matte stages' budgets (keyer 1e-5, OKLCh qualifier 5e-5, HSL qualifier 1e-5), straight color identical to
the `.sourceAlpha` kernel's, and emissive color within the plan's budget.

### Uber kernel

`UberKernel` (`PrismColorMetal/UberKernel.swift`) is one compute pipeline per device whose stages come from
`VideoUniforms` at dispatch time, so changing a plan never compiles. Apps run it while
`PipelineCache.prepare(_:)` reports `.compiling` for the fused kernel. `UberKernel.load(device:)` compiles it
once per device with `VideoUniforms.compileOptions()` and shares that pipeline across loads.

`UberKernel.encode(source:plan:alpha:matte:)` validates the alpha policy and the matte output mode and writes the
descriptor's signal stages, then the color plan, into `VideoUniforms` (32 stages in all, counting the stages
analytic stages expand into; `source.signalStageCount` marks the split), with the sampled curves' and analytic
stages' values in `coefficients` in stage order. `supports(_:)` and `supports(_:plan:alpha:matte:)` say whether a
plan fits; plans with lookup tables, inverse ICC curves, Lab or ink stages, an analytic structure outside the
variant table below, or more than 32 stages require the fused kernel, and `encode` throws a `ColorError` for them
before any GPU work. `makeBindings(_:)` uploads the coefficients into one `curves` buffer; reuse the bindings for
frames with the same descriptor, plan, policy, mode and behavior version. `dispatch(_:plane0:plane1:output:to:)` binds the video
kernel slots, passes the uniforms with `setBytes` at buffer 1 and the uber kernel's own 12-byte parameters (matte
mode, ACES offset and PQ-to-gamma flag) at buffer 2, and dispatches one thread per luma texel. With a matte mode the kernel writes
`VideoMatteOutput`'s combine of lane 3 and the source alpha, as `FusedVideoKernel` does.

**PQ to gamma.** When the complete color plan decodes PQ in RGB lane order, applies a matrix,
then encodes gamma in RGB lane order, the fallback runs these steps directly inside the shared kernel.
It reads the matrix and each exponent from the same uniforms as the interpreter. Source decoding,
alpha handling and stage IDs stay unchanged. Any other sequence uses the interpreter.

**Analytic stages.** An analytic stage's Metal statements depend only on its structure; its values travel in
`curves`. The kernel compiles a fixed table of structures, each as one case of `prismUberAnalytic` made from that
structure's `metalStatements(base: 0)`, where `curves` starts at the stage's offset (`flags`). `encode` emits each
stage's statements and selects the case with the same text, so the uber kernel runs the fused kernel's statements
on the fused program's coefficient layout. Tone curves run as one stage per curve (master, red, green, blue, luma,
in that order) with the point count in `channel` (`ToneCurves.metalStatements(base:pointCount:)`). Float lookup
tables read their sizes and domains from a header in `curves` ahead of the fused samples, 10 scalars per table:
size, scaled minimum, scaled maximum and scale (`FloatLookupTable.metalStatements(base:runtimeLayout:)`); the cube
is sampled from `curves`, as in the fused kernel, so texture slot 2 stays empty. Hue curves evaluate every curve
whose 6-bit point count in `channel` is nonzero, computing offsets at run time on the fused layout
(`HueCurves.metalStatements(base:pointCounts:)`). A CLF Log or Exponent stage runs each channel's lane form from
`prismUberLane` (`metalLane`; 27 forms, one per style and structure), with the forms in `channel` (8 bits per lane,
red lowest) and each lane's parameters at a stride of 10. A qualified grade
runs as its qualifier, its inner stages, then its blend (`QualifiedGrade.metalBlend(exportsMatte:)`); those stages
share the grade's input and matte. The forward ACES 2.0 Output Transform reads its data at the parameters'
`acesOffset`, a base the compiler can prove uniform, so its coefficient loads stay out of per-thread registers; a
plan holds at most one. Not in the table: the inverse `.aces2Output`. The lookup-table header makes a table within
20 scalars of the coefficient limit fit the fused kernel but not the uber kernel. Append new structures at the end
of the table.

The stage kinds and transfer IDs are part of `.v1`:

| Kind | Stage | Fields |
| --- | --- | --- |
| 1 | `.matrix` | `row0`–`row2` |
| 2 | `.transfer`, `.parametric` | `channel`, `function`, `flags` (bit 0 encode, 1 signed reflection, 2 ICC type 0, 3 flat toe), parameters in `row0`, `row1` |
| 3 | `.constantLuminance` | `flags` bit 0 inverse |
| 4 | `.hlgDisplay` | peak and exponent in `row0.xy`, `flags` bit 0 inverse |
| 5 | `.clampNegative` | — |
| 6 | `.clampUnit` | `channel` |
| 7 | `.channels` | two bits per source lane in `channel`, lane count in `flags` |
| 8 | `.sampled` | `channel`, `curves` offset in `function`, sample count in `flags`, `row0.x` is 1 to preserve NaN in `.v2` and 0 in `.v1` |
| 9 | analytic stage | variant in `function`, `curves` offset in `flags`, tone-curve point count, packed hue-curve point counts or CLF lane forms in `channel` |

| Variant | Analytic structure |
| --- | --- |
| 0, 1 | `.gamutCompress` forward, inverse |
| 2 | `.aces2Output` forward (data at `acesOffset`) |
| 3, 4 | `.bt2390ToneMap`, `.filmicView` |
| 5–8 | `.cdl` clamped forward, clamped inverse, unclamped forward, unclamped inverse |
| 9, 10 | `.primaryGrade` with scene-linear, code-value contrast |
| 11, 12 | `.liftGammaGain` per channel, luminance preserving |
| 13–17 | `.toneCurves` master, red, green, blue, luma curve |
| 18–20 | `.chromaKey`, `.spillSuppress`, `.broadcastLegalize` |
| 21–28 | qualifier in OKLCh Rec.709: 21 + axes (bit 0 hue, 1 saturation, 2 luma); 21 also serves every space with no axes |
| 29–35, 36–42 | qualifier in OKLCh Rec.2020 (28 + axes), HSL `.v1` (35 + axes), axes 1–7 |
| 43, 44 | qualified grade blend, without and with an exported matte |
| 45 | `.floatLookup` shaper |
| 46, 47 | `.floatLookup` cube, trilinear, tetrahedral |
| 48, 49 | `.floatLookup` shaper and cube, trilinear, tetrahedral |
| 50 | `.clfLog`, `.clfExponent`: one lane form per channel |
| 51, 52 | `.hueCurves` in linear Rec.709, Rec.2020 |
| 53–59 | HSL qualifier `.v2` (52 + axes), axes 1–7 |

| Function ID | Transfer |
| --- | --- |
| 1, 2 | `.gamma` (exponent in `row0.x`), `.parametric` |
| 3–8 | `.sRGB`, `.bt709`, `.bt2020TwelveBit`, `.pq`, `.hlg`, `.vLog` |
| 9–12 | S-Log3, LogC4, ACEScct, DaVinci Intermediate |
| 13–20 | Log3G10, Canon Log 2, Canon Log 3, Blackmagic Film Gen 5, F-Log, F-Log2, N-Log, D-Log |
| 10000 + EI | LogC3 at each tabulated exposure index |

Fixed transfers use the same `TransferFunction.metalExpression` text as the fused kernel, constant luminance
the same `metalStatements`, and matrices `MetalStageEmitter.matrix(rows:)`; gamma, parametric curves and the
HLG OOTF read their parameters from the uniforms. The kernel's register use, and so its occupancy, is set by its largest analytic
variants, the hue curves (832 threads per threadgroup, 896 without them): on an M1 Pro in release builds a 4K
10-bit 4:2:0 PQ → Rec.709 frame takes 6.3 ms (1.7 ms fused), a graded ACES Rec.709 frame from 10-bit 4:2:2 S-Log3
41 ms (21 ms fused), the ACES preset with a `.cube` look (1D shaper and 33³ cube) 34 ms (17 ms fused), and the
uncached uber compile about 1.0 s. `UberKernelTests` compares it with the fused kernel built from the same
pieces: identical bits for fixed expressions, within 2 ULP where a runtime exponent meets a constant the fused
kernel folds, and ΔE00 0 for a 4:2:0 PQ → Rec.709 frame; one pipeline serves hundreds of uniform changes across
every curve. It pins the variant table, checks that every supported structure encodes with `MetalProgram`'s
coefficient layout and keeps its variants when its values change, and that unsupported structures throw. On the
device, against `FusedVideoKernel`: the ACES and wide-gamut presets from a 10-bit 4:2:2 S-Log3 frame to each preset
display, without and with CDL and grade looks, every supported grading and keying structure on an RGBA float
frame, and a keyer with spill suppression and a matte-exporting qualified grade under every matte mode with
straight and emissive alpha are identical bit for bit, so the fused kernel's budgets apply; the presets are also
held to the preset budgets against the CPU `Double` plan ([Display rendering](rendering.md)). Float LUTs, CLF Log
and Exponent and hue curves match the fused kernel bit for bit at several sizes and point counts, special values
included, alone and as looks in both presets, except adjacent inverse CLF Log pairs, which the fused compiler
cancels (within 2.4e-7 below 1 and 2.9e-7 relative). One pipeline serves 224 analytic value changes, and 90 more
across LUT samples, sizes and domains, CLF parameters and hue-curve knots and counts. In release builds it times a 3840×2160 10-bit 4:2:0 PQ → Rec.709 frame and a graded
ACES Rec.709 frame and an ACES frame with a `.cube` look from 10-bit 4:2:2 S-Log3 on both paths with
command-buffer GPU timestamps, holds each uber ACES frame within 2.5 times its fused time, times the uncached uber
compile, and prints the machine model.

### Fused kernel cache

`PipelineCache` (`PrismColorMetal/PipelineCache.swift`) compiles compute pipelines off the calling thread
and caches them for one device. Make one per device an app renders with and share it; it is safe from any
thread. A `PipelineRequest` names the MSL source, the kernel function and the compile options for a device;
build it once, since building hashes the source. `PipelineRequest(program, device:)` requests a plan's fused
`convertSamples` kernel from `MetalProgram.source`; bind its host data with `MetalTables(program, device:)`,
which allocates the table and coefficient buffer without compiling anything. Apps that fuse color into
their own kernels use `MetalProgram.function(named:)` and `helperSource` instead and cache their kernel
through `PipelineRequest(source:function:options:device:)`. Both request initializers default to `VideoUniforms.compileOptions()`. Pass explicit Metal compile
options when matching an ICC kernel built directly through `MetalResources`.

| Call | Behavior |
| --- | --- |
| `prepare(_:)` | Every frame: returns `.ready(pipeline)`, or `.compiling` (run the uber kernel) or `.failed`, and starts the compile on first use. Never waits |
| `pipeline(_:)` | Waits for the pipeline; throws its `PipelineFailure`, or `CancellationError` for a cancelled waiter (the compile continues) |
| `status(_:)` | The status without starting a compile, including `.notStarted` |
| `remove(_ key: PipelineKey)`, `removeAll()` | Drop ready and failed entries; in-flight compiles stay |

Requests for one key compile once, however many callers ask at the same time. A compile failure (`.library` with the
compiler's diagnostic, `.function`, `.pipeline` or `.archiveMiss`) stays cached until removal or eviction.
The cache evicts least-recently-used ready or failed entries to meet `capacity` (default 64). In-flight
compiles can temporarily exceed capacity, and the cache trims again when a compile finishes. Dropping
an entry releases only the cache's reference; a pipeline a caller holds keeps working.

`PipelineKey` is a SHA-256 digest of the domain tag `PrismColor.PipelineKey.1` followed by four fields
(`source`, `function`, `options`, `registryID`), each written as its UTF-8 name, a zero byte, a little-endian
`UInt64` byte count and its UTF-8 bytes. `options` is one `name=value` line per codegen property of
`MTLCompileOptions` (language version, math mode, floating-point functions, invariance, optimization level,
symbol visibility, undefined symbols, threadgroup limits, logging, and the conversion rounding mode where the
OS has it) and one line per preprocessor macro sorted by name. The cache compiles with options rebuilt from
that snapshot, so a pipeline is always built from exactly what its key hashes. Values the emitters write into
the source (matrices, curve parameters) are part of the key; host data bound at encode time (the `curves`
buffer, the lookup table, `VideoUniforms`) is not part of a pipeline and so not part of its key. Dynamic
libraries are not supported.

An app may pass an `MTLBinaryArchive`. Every pipeline is then created with it in `binaryArchives`. Under
`.compile` a miss compiles and adds the functions to the archive, which `serializeArchive(to:)` writes to a
URL the app chooses. Under `.fail` pipelines are created with `MTLPipelineOption.failOnBinaryArchiveMiss`, so
only archived code is used. `MTLBinaryArchive.h` recommends filling archives during development and shipping
them with the app: fill one with `.compile` in development builds, ship it, and load it in release builds,
where `.compile` still covers plans the archive lacks. Pipeline creation against an archive runs one at a time
on the archive's queue. `PipelineCacheTests` checks coalescing, readiness, failures, eviction, the archive
round trip, the frozen key digest, and that a cached plan pipeline matches `MetalResources` bit for bit.

## ICC assets in scene-linear working spaces

`SceneBridge` (`PrismColorApple/SceneBridge.swift`) joins ICC-tagged device color to scene-linear RGB.
Use `SceneBridge(from:to:options:behavior:)` with an `AppleProfile` and target `RGBEncoding`.
Options default to `ConversionOptions()` and behavior to `.v1`. The
target uses `reference: .scene`, `.gamma(1)`, nominal codes `0...1` and diffuse white `.relative(1)`; other
targets throw.

The ICC leg is a `ColorConversion` to the system Display P3 profile through its extended linear output
(`inspectPlan(linearDisplayP3: true)` and `linearDisplayP3(_:)`): ColorSync's linear P3 reference for a linked
conversion, and for an owned `.prismV1` conversion the same pre-encoding plan and reference as the
owned display path. It owns media-white scaling, perceptual black adjustment and black point compensation. `EncodingConversion` from linear Display P3 to the target
supplies one zero-offset `.matrix` with the target's declared chromatic adaptation. The matrix maps P3 unit
white to target unit white and carries signed and above-one values through.

`.v1` qualifies perceptual, relative colorimetric and saturation: with a nil ICC policy and black point mode
`.off` or `.colorSyncOption`, and with `.prismV1` and `.off` or `.iso18619` when the conversion
selects the owned route. `SceneBridge.enabledIntents(behavior:)` lists the linked intents and
`enabledIntents(policy:behavior:)` those for an explicit policy. Absolute colorimetric, the `.specification`
policy, other black point modes and an owned request that falls back to ColorSync return `.unsupported`, and
`convert(_:)` throws for them. The owned CPU result equals the owned display conversion followed by the
working-space matrix exactly. Each enabled intent agrees with a direct ColorSync link to a generated
Bradford matrix/TRC profile for linear Rec.709, Rec.2020, ACEScg, DaVinci Wide Gamut and ARRI Wide Gamut 4
within 8e-4 relative above 1/16 of diffuse white and 5e-5 absolute below it, from sRGB, Adobe RGB (1998),
ROMM RGB and Generic CMYK sources. The CAT02 and CAT16 matrices are checked against `EncodingConversion`
separately, since an ICC profile always adapts with Bradford.

`inspectPlan()` returns the ICC stages followed by the working-space matrix, or the diagnostic. Run it on
the `samples` kernel with packed `float4` input; RGB lands in the leading three lanes. `convert(_:)` takes one
straight sample in the leading `inputChannels` lanes: RGB, gray and CMYK as nominal 0...1 codes, Lab in
ColorSync's normalized coordinates (L/100, a/256 + 0.5, b/256 + 0.5) and XYZ unscaled. Alpha travels
separately. Above 1/16 of diffuse white, Metal agrees with the CPU reference within 3e-6 relative
for RGB and 3e-3 for CMYK. The absolute bounds below that floor are 1.875e-7 and 0.0001875.
The CMYK path uses a hardware-filtered CLUT. A system Display P3 source decodes through its own ICC
TRCs before the working-space matrix. System Generic Gray and Generic Gray Gamma 2.2 sources have CPU references
and Metal plans, linked and owned; Generic Gray Gamma 2.2 agrees with a direct Bradford ColorSync link within the
linked budget above, and owned gray agrees with Metal within the RGB bounds.
A source whose linked leg has no linear Display P3 reference has no bridge.
`SceneBridgeTests` freezes CPU fixtures for each source and the per-intent comparison.

## Rendering and analysis

1. Choose a [display rendering transform](rendering.md) and build a
   [display or export pipeline](rendering.md#colorpipeline).
2. Add [looks and grading](looks.md) in the pipeline's declared working and grading encodings.
3. Use [video scopes](scopes.md) on the signal or linear light appropriate to each scope.
4. Send the result to the [EDR display](#edr-display), or use the [Rec.709 viewer and export
   policies](#rec709-viewing-and-export-tagging) for an SDR signal.

## HDR light-level analysis

`LightLevelAnalysis.analyzeFrame(_:width:height:input:behavior:)` (`PrismColorCore/LightLevelAnalysis.swift`) takes
straight BT.2020 RGB pixels in row-major order, with positive dimensions whose product equals the sample count;
the count is validated before anything is read or allocated. Supply only the active picture: omit letterbox and
pillarbox padding, and keep black pixels inside the picture. `.displayLinear` (the default) takes cd/m²; `.pq`
takes range-decoded PQ codes, clamps each channel to [0, 1] and applies the ST 2084 EOTF
([BT.2100-3 Table 4](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2100-3-202502-I%21%21PDF-E.pdf)).
Both treat negative and non-finite channels as zero and keep the pixel in the active-area count.

With `behavior: .v1`, following CTA-861-H Annex P and its §6.9.1 definitions, the frame peak is the largest
max(R, G, B) in the frame, and the frame average sums the same per-pixel maxima in `Double`, left to right and top
to bottom from zero, then divides once by the active pixel count. If the sum overflows, a second pass sums each
pixel maximum divided by the peak in the same order, divides by the count, caps the ratio at 1 and multiplies by
the peak.

The per-frame histogram has 1,024 linear bins over 0…10,000 cd/m² of BT.2020 luminance
Y = (0.2627R + 0.6780G) + 0.0593B
([BT.2020-2 Table 4](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2020-2-201510-I%21%21PDF-E.pdf)): with
t = Y / 10,000, values in [0, 1] land in `min(floor(t × 1024), 1023)`, the scopes' bin rule, and values outside it
contribute no count.

`ClipAccumulator.append(_:)` takes one frame at a time; MaxCLL is the largest frame peak and MaxFALL the largest
frame average. `contentLightLevel` rounds each up to an integer cd/m² and saturates at 65,535, giving the
`ContentLightLevel` an HDR10 export writes. CTA-861-H gives 16-bit fields in 1 cd/m² steps without a rounding
direction; rounding up keeps them upper bounds, as the SEI message's semantics
([ITU-T H.274 §8.10](https://www.itu.int/epublications/publication/itu-t-h-274-v3-2023-09-versatile-supplemental-enhancement-information-messages-for-coded-video-bitstreams))
expect. Zero means an unspecified bound. `LightLevelAnalysisTests` freezes single-highlight, uniform and mixed
frames, the clip payload bytes, rounding and saturation, invalid input and the histogram bins.

On the GPU, `LightLevelKernels.load(device:)` (`PrismColorMetal/LightLevelKernels.swift`) shares one analysis pipeline
per device. `encode(frame:activeRect:input:to:)` reads straight BT.2020 RGB from the active rectangle of a
shader-readable `rgba16Float` or `rgba32Float` texture with identity swizzles, in display-linear cd/m² or range-decoded
PQ codes (a uniform, not the source), validating the texture and rectangle before allocating. Integer atomics give
the exact peak and sixteen merged 1,024-bin histogram shards; per-SIMD-group partial sums fold in `Double` on
readback, and samples near a histogram cut are recorded and binned with the CPU rule. `Readback.read(after:)` returns
the CPU reference's peak and histogram exactly and the frame average within 5e-6 relative for display-linear input
and 1e-3 for PQ (measured 7e-12 and 5e-8 on 4K frames). When the near-cut buffer (32,768 records) overflows or the
error bounds cannot certify the average or its metadata rounding, readback replays the active rectangle through the
CPU reference, so keep the frame's pixels available until readback; this costs a CPU pass over the frame and is
rare for natural images. Feeding each frame's result to `ClipAccumulator` gives the CPU path's `ContentLightLevel`.
A 3840×2160 `rgba16Float` frame takes about 1.3 ms (display-linear) and 1.6 ms (PQ) on an M1 Pro.

## HDR10+ dynamic metadata

`HDR10Plus` (`PrismColorCore/HDR10Plus.swift`) parses and writes one ITU-T T.35 registered payload as ANSI/CTA-861-H
Annex S (Tables 167–172) lays it out: `B5 00 3C 00 01 04` (United States, HDR10+ provider and
provider-oriented codes, application identifier 4), then the application mode. Field semantics follow
[SMPTE ST 2094-40](https://pub.smpte.org/doc/st2094-40/20200409-pub/st2094-40-2020.pdf) (Application 4) and
[ST 2094-1](https://pub.smpte.org/pub/st2094-1/st2094-1-2016.pdf). Mode 1 (HDR10+) has one full-picture window and a
target maximum in whole cd/m². Legacy mode 0 has one to three windows and optional peak-luminance grids and
saturation weights; legacy target codes through 10,000 are whole cd/m² and larger valid codes are 0.0001 cd/m²
steps. The model holds integer wire units and validates every field and count before reading or writing; write →
parse and parse → write are exact.

Window geometry uses inclusive pixel coordinates and clockwise rotation in whole degrees; call
`validatePictureDimensions` when the containing picture is known, and check the legacy ellipse overlap rule in the
caller. Peak-luminance grid entries are multiples of 1/15 of the nominal peak. MaxSCL, AverageMaxRGB and
distribution values are multiples of 0.00001 of the 10,000 cd/m² PQ reference ([ST 2084](https://pub.smpte.org/pub/st2084/st2084-2014.pdf)),
0.1 cd/m² per code. The bright-pixel fraction (1/1000 units) is zero in the CTA payload. Knee coordinates use
1/4095 steps, Bézier anchors 1/1023 steps, and the legacy saturation weight 1/8 steps with an implicit default of 1.
In mode 1 the 5% and 10% distribution slots are reserved markers (0 and 255). Parsing keeps any in-range value
there by default, as existing streams such as AOM's Sparks AV1 conformance sample carry; pass
`allowNonstandardDistributionMarkers: false` to require the markers. Metadata built in code or generated always
carries them.

`HDR10PlusGeneration.frame` makes one mode 1 metadata set from one active picture, treated as a one-frame scene,
from straight BT.2020 RGB in display-linear cd/m² or range-decoded PQ (`LightLevelAnalysis.Input`). Negative and
nonfinite samples become 0; linear samples cap at 10,000 cd/m² and PQ codes at 1 before the ST 2084 EOTF. With
m = max(R, G, B) per pixel, MaxSCL is each channel's maximum, AverageMaxRGB is Σm / pixelCount (row-major `Double`
sum), and each value's code is round(10 · cd/m²) with ties away from zero. Percentile p is the one-based rank
⌈pixelCount · p / 100⌉ in ascending m with duplicates kept, read from a histogram of m codes (rounding is monotone,
so binning at the wire precision gives the same code without storing pixels). The wire percentages are 1, 5, 10,
25, 50, 75, 90, 95 and 99, and the 99 slot holds the 99.98th percentile (ST 2094-40 Annex C). Generation leaves the
tone curve, both peak-luminance grids and saturation mapping absent. The Metal overload reads an `rgba16Float` or
`rgba32Float` texture, ignores alpha and gives the same metadata byte for byte. The texture must use
identity RGB swizzles because a blit reads storage order. Views that remap RGB throw `ColorError`.
An alpha-only swizzle is allowed.

`HDR10PlusCarriage` (`PrismColorVideo`) wraps the payload as an HEVC prefix SEI NAL unit (ITU-T H.265: registered
user data, payload type 4, single layer, temporal ID 0) with RBSP trailing bits and emulation-prevention bytes; the
caller adds the container's length prefix or Annex B start code and places it before the access unit's first VCL
NAL. It also reads, writes and removes the CoreMedia per-sample HDR10+ attachment (little-endian `CFData`
beginning `0xB5`, `CMSampleBuffer.h`). The macOS 26 SDK has no HDR10+-specific VideoToolbox encoder input, so
metadata reaches an Apple-encoded stream only through the caller's muxing.

`HDR10PlusTests` checks the ST 2094-2 Table B.4 field values re-encoded in CTA wire order, the Annex C percentile
example, every range and count rejection and truncation, AOM's Sparks payload byte for byte, and generation on
synthetic frames; `HDR10PlusCarriageTests` checks the SEI size and emulation prevention and the CoreMedia
attachment round trip.

## Broadcast-legal checks

`BroadcastLegal(bitDepth:matrix:behavior:)` (`PrismColorCore/BroadcastLegal.swift`) describes narrow-range BT.709 or
BT.2020 non-constant-luminance video at 8, 10 or 12 bits, with inclusive unpacked code limits and the matching
`VideoRangeTransform` signal limits. R′G′B′ and Y′ have preferred and permitted bounds from
[EBU R 103 v3.0](https://tech.ebu.ch/docs/r/r103.pdf) Annex 1 Table 1; Cb and Cr use the total SDI code bounds of
Annex 2, since Table 1 gives no preferred chroma limits. The same limits apply to both matrices.

| Depth | R′G′B′ / Y′ nominal | R′G′B′ / Y′ preferred | Cb / Cr nominal | Permitted codes |
| --- | --- | --- | --- | --- |
| 8 | 16–235 | 5–246 | 16–240 | 1–254 |
| 10 | 64–940 | 20–984 | 64–960 | 4–1019 |
| 12 | 256–3760 | 80–3936 | 256–3840 | 16–4079 |

In range-decoded signal units the preferred R′G′B′ and Y′ interval is −11/219…230/219 at every depth (about −5% to
105%). `classifyRGB` and `classifyYCbCr` classify each component of straight, range-decoded samples as `.legal`,
`.outOfPreferred` or `.outOfPermitted`; `classifyGamut` flags Y′CbCr whose recovered R′G′B′ leaves the preferred
interval. R 103 recommends quarter-band horizontal and half-band vertical filtering before the check (per field for
interlaced video) and reports a gamut excursion when it covers more than 1% of the active picture; the engine returns
per-pixel flags and leaves filtering and area statistics to the app.

`BroadcastLegalizer` (stage `.broadcastLegalize`) is an opt-in soft clip on straight, range-decoded R′G′B′, PrismColor's
own definition: samples inside the preferred interval return bit for bit, signed zero included; beyond either knee the
output sits w / (1 + d / w) inside the permitted edge, with w the knee-to-edge distance and d the excursion past the
knee, so the shoulder is monotonic, meets the identity with slope 1 and never reaches the edge. NaN passes through and
infinite excursions map to the permitted edge; alpha passes through. Its values travel in `curves`. The GPU
classification matches the CPU at every code value (a chromatic `Float` de-matrix can round across a threshold only
when it lands within rounding of it), and the Metal legalizer stays within 0.001 of a code at 8, 10 and 12 bits.
`BroadcastLegalTests` freezes the limits, the classification at and around every limit, and the legalizer's output.

## EDR display

`EDRDisplay.swift` in `PrismColorVideo` holds screen headroom, the headroom roll-off and the `CAMetalLayer`
targets. Component values are display-referred, with SDR white at 1.0.

### Headroom

`EDRHeadroom` holds the three public `NSScreen` values (AppKit `NSScreen.h`) and nothing else:

| Property | `NSScreen` source | Meaning |
| --- | --- | --- |
| `current` | `maximumExtendedDynamicRangeColorComponentValue` | Current component ceiling; 1.0 until a context on the screen requests EDR |
| `potential` | `maximumPotentialExtendedDynamicRangeColorComponentValue` | Largest value the screen can show with EDR enabled |
| `reference` | `maximumReferenceExtendedDynamicRangeColorComponentValue` | Ceiling for reference rendering, or 0 when the screen has none |

`EDRHeadroom(screen:)` reads a screen on the main actor; `EDRHeadroom(current:potential:reference:)` takes
injected values, which is how the tests run on any Mac. Non-finite or sub-1.0 `current` and `potential`
become 1.0. A non-finite or non-positive `reference` becomes 0, and a positive one below 1.0 becomes 1.0.
AppKit posts `NSApplication.didChangeScreenParametersNotification` when the current value changes, so apps
read a new `EDRHeadroom` then.

`ceiling(for:)` picks the value content is fitted to. `.current` uses `current`. `.reference` uses
`reference` when the screen reports one and `current` otherwise. `NSScreen.h` states that the display may
adjust values beyond the reference ceiling, so reference presets fit to it. Reference mode is recognized only
through a nonzero `reference`.

### Headroom roll-off

`EDRRollOff` is PrismColor's own curve and takes `behavior:` (`.v1`). With knee `k` and ceiling `H`,
`0 ≤ k ≤ H`, `H > 0`:

```text
f(x) = x                                    for x ≤ k
f(x) = k + (H − k) · t / √(1 + t²)          for x > k, k < H,  where t = (x − k) / (H − k)
f(x) = min(x, H)                            for k = H
```

- Below and at the knee the curve is the identity, negative values included.
- At the knee the value, slope (1) and curvature (0) match the identity, so the curve is C² there. Above it,
  `f(k + h) = k + h − h³ / (2(H − k)²) + O(h⁵)`.
- For `k < H`, the mathematical curve is strictly increasing and approaches `H` asymptotically. An input at the
  ceiling, `x = H`, maps to `k + (H − k) / √2`.
- `v1` evaluates the factor as `1 / √(1 + 1/t²)`, which equals `t / √(1 + t²)` for `t > 0`. Every step is a
  correctly rounded operation that never decreases with `t`, so `Float` and `Double` results never decrease as
  `x` grows. Large `t` makes the factor exactly 1. The result is clamped to `H`, `+∞` maps to `H` and NaN
  stays NaN.
- `apply` is generic over `BinaryFloatingPoint`. The `SIMD3` form works per component, because the screen
  headroom limits each component.

`EDRRollOff(headroom:kneeFraction:)` derives the knee from a headroom `H ≥ 1` as
`k = min(H, max(1, kneeFraction · H))`, with `kneeFraction` in `[0, 1]` and 0.75 by default. SDR white and
everything below it pass unchanged at every headroom. At `H = 1` the knee meets the ceiling and the curve clips
at SDR white. Default knees are 1.5 at 2×, 3.75 at 5× and 12 at 16×. `EDRHeadroom.rollOff(policy:)` builds the
curve for `ceiling(for: policy)`. `EDRRollOff(knee:ceiling:)` takes explicit values. Frozen `Double` and
`Float` fixtures are in `EDRDisplayTests`.

### Layer targets

`EDRDisplayTarget.configuration` is an `EDRLayerConfiguration` holding plain values. `apply(to:)` sets
exactly `pixelFormat`, `colorspace`, `wantsExtendedDynamicRangeContent` and `edrMetadata` on a
`CAMetalLayer`, and leaves the layer unchanged if the color space cannot be created.

| Target | Pixel format | Color space | EDR | `CAEDRMetadata` | Content |
| --- | --- | --- | --- | --- | --- |
| `.extendedLinearDisplayP3` | `rgba16Float` | `extendedLinearDisplayP3` | yes | none | Linear, SDR white 1.0, rolled off to the headroom |
| `.extendedLinearRec2020` | `rgba16Float` | `extendedLinearITUR_2020` | yes | none | Linear, SDR white 1.0, rolled off to the headroom |
| `.rec2100PQ(_:)` | `rgb10a2Unorm` | `itur_2100_PQ` | yes | `hdr10(minLuminance:maxLuminance:opticalOutputScale: 10000)` | PQ signal |
| `.rec2100HLG` | `rgb10a2Unorm` | `itur_2100_HLG` | yes | `hlg` | HLG signal |
| `.sdrRec709BT1886` | `rgb10a2Unorm` | Generated Rec.709 BT.1886 | no | none | Display-encoded Rec.709 |
| `.sdrDisplayP3` | `rgb10a2Unorm` | `displayP3` | no | none | Display-encoded Display P3 |

- The extended linear targets carry no metadata. `CAMetalLayer.h` states that the layer then renders samples
  without tone mapping and may clamp values above the current headroom. Content goes through `EDRRollOff`
  before it reaches the layer, as `rollsOffToHeadroom` says.
- The PQ and HLG targets are for reference presets. The signal sits in a normalized format, for which
  `CAEDRMetadata.h` assumes an optical output scale of 10,000. The description states that value.
  `EDRMasteringLuminance` holds the mastering display's minimum and maximum in cd/m², with
  `0 ≤ minimum < maximum ≤ 10000`. With HLG metadata the system applies the HLG OOTF for the display
  (`CAEDRMetadata.h`).
- `.sdrRec709BT1886` uses ITU-R BT.709-6 primaries and D65 white with the BT.1886 zero-black exponent 2.4. Its
  ICC profile comes from `ICCWriter` and is byte-identical to the catalog's `rgb.709-24` entry
  (`EDRLayerColorSpace.profile()`).

## Rec.709 viewing and export tagging

`Rec709DisplayPolicy.previewPlan()` defaults to ITU-R BT.1886 with zero black and BT.709 D65
primaries. The plan takes straight Float32 Rec.709 R′G′B′ after signal range and matrix decoding, with
reference black at 0 and white at 1. It clips to this SDR signal range and returns display-linear
Rec.709 RGB relative to white. With a destination `CGColorSpace`, it returns RGB in that display's
encoding. Named linear sRGB, extended linear sRGB and extended linear Display P3 destinations
return linear values. Other supported RGB destinations return normalized display codes. Carry alpha alongside the three color channels.
[ITU-R BT.1886, Annex 1](https://www.itu.int/rec/R-REC-BT.1886/en)
[ITU-R BT.709-6, Table 1](https://www.itu.int/rec/R-REC-BT.709-6-201506-I/en)

Opt in with `previewPlan(policy: .applePlayback, to: display)` on the viewer output. Timeline pixels
stay in their working encoding. The Apple plan uses a frozen measurement of
`CVImageBufferCreateColorSpaceFromAttachments` with BT.709 primaries, transfer and matrix, followed
by `CGColor.converted(to:intent:options:)` with relative colorimetric intent and nil options.
The measurements use extended linear sRGB for the signal curve and extended linear Display P3 for
the primary conversion. Tests compare the plan against live CoreGraphics conversions in sRGB and
Display P3. For other RGB display profiles, ColorSync samples a relative colorimetric display table
with black point compensation off. Reuse the plan until the viewer's policy or destination changes.
[CoreVideo attachment-derived color space](https://developer.apple.com/documentation/corevideo/cvimagebuffercreatecolorspacefromattachments(_:))
[CoreGraphics color matching](https://developer.apple.com/documentation/coregraphics/cgcolor/converted(to:intent:options:))

`Rec709ExportTagging.export(range:chromaLocation:behavior:)` returns a `VideoSignalDescription` and
an optional pixel plan. The defaults are narrow range, nil chroma location and `.v1`.
`.bt709` returns `(1, 1, 1)`. `.explicitGamma` returns `(1, 2, 1)` with
a gamma level of 2.4. Both use the original export pixels. `.measuredCompensation` returns
`(1, 1, 1)` and a plan that inverts the measured Apple curve after the BT.1886 EOTF to preserve
BT.1886 appearance in the measured Apple path. Apply it to normalized straight Float32 Rec.709
R′G′B′ mastered for BT.1886, before Y′CbCr conversion, range mapping and quantization. The plan
returns compensated R′G′B′ in the same nominal range. The export writer applies the returned tags.

## Codec qualification

`MetalVideoBridgeTests` checks `VTDecompressionSession` output for ProRes 422, ProRes 4444 with
alpha and HEVC Main 10. The measured Apple silicon defaults are `x420` for HEVC Main 10, `y416` for
ProRes 4444 and packed 4:2:2 `v216` for ProRes 422, which the [Metal bridge](#metal-texture-cache-bridge)
reads directly; the tests check both the native output and an explicit `v216` request on synthetic ProRes 422
frames.

`VideoToolboxRoundTripTests` qualifies the codecs with synthetic Y′CbCr bars and ramps built from the engine's own
matrices and range math, through VideoToolbox in memory and through a QuickTime file (`AVAssetWriter` →
`AVAssetReader`), requesting `x422`, `y416` or `x420` for Metal; every decoded buffer passes `makeFrame`. ProRes
422 HQ and HEVC Main 10 reconstruct every tested 10-bit code on the measured M1 Pro at quality 1, with a
test allowance of one code. Without a hardware ProRes encoder, as on a virtual machine, VideoToolbox's pixel
conversion can resample ProRes 422 HQ chroma, and the first chroma sample after a hard edge takes a quarter of its
left neighbor. The suite allows that blend at those samples only, and one code everywhere else. ProRes 4444 and 4444
XQ measure zero error on flat bars and up to 1.125 of a 12-bit code on ramps and edges. The suite allows one code for
flats and two for ramps and edges.
It requires exact 16-bit alpha. ProRes 422 HQ keeps Rec.709 `(1, 1, 1)`
and `(1, 2, 1)` tags but drops the chroma location, and an explicit 2.4 gamma level reads back as
2.399993896484375 after 16.16 quantization (the standalone CoreVideo buffer stores 2.399999998509884).
Compare gamma levels with a tolerance.
An Apple Log clip keeps its separate log attachment and format extension; pass an explicit signal description to
the bridge for it. HEVC Main 10 keeps the PQ and HLG tags and the left chroma location, and the PQ clip keeps its
mastering display color volume and content light level byte for byte. The test skips a codec path
if the platform reports that its encoder or decoder is unavailable.
