# Color engine

## Which path owns the numbers

Use `EncodingConversion` when both ends have an owned analytic definition. Use
`ColorConversion.make(from:to:options:)` for supplied profiles, including external RGB matrix profiles
and LUT profiles. An ICC digest identifies bytes. It never selects an analytic approximation.
`ICCWriter` derives portable profiles from supplied colorants and curves. Keep external profile bytes
intact when assigning, embedding or saving them.

## Profiles and the Apple bridge

`ICCProfile(bytes:)` retains the complete payload, including trailing bytes, and hashes it with SHA-256.
Header and tag reads stop at the header's declared size. Shared tag payloads are legal. Partially
overlapping payloads, out-of-bounds offsets and truncated known fields throw.
Misaligned payloads, repeated signatures and unknown header intents are recorded in `issues`. Inspection uses the first occurrence of a repeated signature. An unknown intent is nil. Multilingual text prefers en-US, then the first record. `tagSignatures` also exposes unknown tag names.

Chroma's default CMYK preview uses relative colorimetric intent and ISO 18619 compensation.
Retain the assigned profile and convert packed inks as follows.

```swift
let icc = try ICCProfile(bytes: bytes)
let press = try AppleProfile(icc, expecting: .cmyk)
let assignment = ProfileAssignment(profile: icc, origin: .embedded)

let p3 = try AppleProfile.colorSyncNamed(kColorSyncDisplayP3Profile.takeUnretainedValue())
let options = ConversionOptions(intent: .relativeColorimetric,
                                blackPoint: .iso18619, policy: .prismV1)
let preview = try ColorConversion.make(from: press, to: p3, options: options)
let rgb = try preview.convert(inkCodes)  // [UInt8], [UInt16] or [Float] → [Float]
```

`AppleProfile` verifies with ColorSync and checks the CoreGraphics model against the header. Supported
document models are RGB, CMYK, monochrome, Lab and XYZ. Use `AppleProfile.named` for CoreGraphics
space names and `AppleProfile.colorSyncNamed` for ColorSync names. `InstalledProfile.all` returns
every profile ColorSync lists. Enumeration deduplicates canonical paths. `load()` reads and validates full bytes on demand.

With `policy: nil`, these platform modes use the selected intent on both ColorSync entries.

| Mode | Numerical contract |
| --- | --- |
| `.off` (default) | One linked transform with the ColorSync black point flag false at both ends. |
| `.colorSyncOption` | One linked transform with both flags true for ColorSync compatibility. |
| `.neutralXYZScale` | Two-leg D50 XYZ mapping. Measure round-tripped black after clamping the device codes, limit the measured Y to 0…0.5, then scale and offset toward D50. Differences ≤ 1e-5, absolute intent and Lab/XYZ endpoints use the direct transform. Both flags stay false. |

The cache keys both digests and the complete options, including policy. A shared conversion is immutable and performs a
warm-up before publication. Large conversions use disjoint 4,096-sample chunks. Input is packed, straight
color. Integer channels span their entire unsigned code range in native byte order. Platform transforms receive the original integer precision. Float channels use the CMM's native encoding, including normalized Lab
(L/100, a/256 + 0.5, b/256 + 0.5) and unscaled XYZ. The raw-buffer overload accepts an explicit
`SampleLayout`. Callers own alpha and association.

## ICC evaluation policy

Select the policy and compensation independently. For document conversion:

```swift
let options = ConversionOptions(intent: .relativeColorimetric,
                                blackPoint: .iso18619, policy: .prismV1)
let route = try ColorConversion.preflight(from: press.profile, to: p3.profile, options: options)
let transform = try ColorConversion.make(from: press, to: p3, options: options)
let rgb16 = try transform.convert16(packedInks)
```

Use `.specification` for literal tag evaluation and `.off` for uncompensated conversion.
With no ICC policy, `.iso18619` selects `.specification`. The `.colorSyncOption` and `.neutralXYZScale`
modes require ColorSync. Both preflight and the constructed transform's `route` distinguish
`.owned(policy)`, `.colorSync` and `.colorSyncFallback(reason:)`. When the options request owned
evaluation, preflight inspects the selected ICC stages and any auxiliary legs needed for ISO estimation.
Malformed supported tables throw. Platform validation and transform construction can still fail after preflight.

`ICCConversion` is the pure Swift, Double-precision reference for v2 and v4 RGB, CMYK and gray device
channels. If either leg has a D2B or B2D tag for the requested intent and direction, the pair delegates
to ColorSync. Otherwise `ICCProfileLeg` selects the intent's A2B or B2A slot, using relative colorimetric
A2B1 or B2A1 for absolute intent. If the slot is absent, it tries the perceptual slot, then matrix/TRC or
gray TRC when neither table is present.
Device links specify both endpoints. Pass the raw link to `DeviceLinkConversion`, which uses
ColorSync's device-to-device direction and the embedded intent. Lab and XYZ device endpoints use the
platform bridge. ISO 18619 supports Lab, RGB, CMYK and gray device endpoints.

`ICCLookup` checks the complete input, grid and output extents before retaining a view of the tag.
It applies the optional PCSXYZ matrix, the per-channel input shapers, multilinear CLUT interpolation
(last axis varies fastest), then the output shapers. The PCS side of lut8 uses eight-bit Lab. A lut8
with XYZ PCS delegates to ColorSync. The PCS
side of lut16 uses legacy Lab (L*=100 at 0xff00 and neutral chroma at 0x8000) or unsigned 1.15 XYZ.
This tag-specific encoding applies to both profile versions. A gray TRC represents Y for PCSXYZ and
normalized L* for PCSLAB. RGB TRCs feed the tagged matrix columns. Sampled curves use piecewise-linear
interpolation and the plateau inverse from ICC Annex F.1. Parametric curves use the tagged coefficients.

`ICCMultiFunction` evaluates v4 lutAToBType and lutBToAType for the supported device layouts.
Forward order is A curves, CLUT, M curves, affine matrix, B curves. Reverse order is B curves,
affine matrix, M curves, CLUT, A curves. B is required. A and CLUT occur together, as do M and matrix.
CLUT axes may differ in length and have interleaved 8- or 16-bit output tuples.
Both policies use bounded unsigned stages, actual curve ordinates at zero, full-range v4 Lab
and unsigned 1.15 XYZ regardless of CLUT precision. Bounding each M-curve output before the forward
matrix limits super-white contributions independently. Clipping the input of a reverse shaper
preserves its encoded black offset. No profile identity participates in these decisions.

Element ranges are checked against the tag, with aligned offsets and shared curve records.
Embedded curves are limited to 1,048,576 samples. Packed evaluation prepares the first shapers by
integer code and grids up to 1,048,576 nodes. Larger grids use byte-backed interpolation.
`devicePlan()` compiles the bounded device conversion including both PCS codecs. It shares the
stored stages with the CPU and the display plan. `TransformPlan` limits each sampled curve to 65,536 entries.

### Frozen numerical conventions

The specification policy uses the ICC Lab coordinates and the ratio of tagged media whites for absolute
intent. `.prismV1` freezes the following choices across profiles:

- Address a lut8 PCS-to-device Lab table at L*/100 and (chroma + 128)/256 for each chroma axis.
- Decode lut8 device-to-PCS output with the literal 8-bit Lab encoding.
- On a direct uncompensated Lab PCS to XYZ PCS connection, bound each negative XYZ component to zero
  before the destination stage. The ISO-compensated connection carries signed XYZ through the map.
- For absolute intent, use D50 as the media white of display profiles and the tagged white for other classes.
- Interpolate input and output tables linearly and the CLUT multilinearly in all input dimensions.
- Use the profile's original matrix and TRCs, including pure powers and broadcast transfer functions.
- Under relative colorimetric intent, zero ink maps to exact additive device white in RGB and gray.
  The PCS illuminant can differ from the sum of a destination’s quantized colorants.
- Round bounded device output to nearest, with half-code ties upward, at the requested integer depth.

`convert8` and `convert16` take straight, packed unsigned codes spanning the full range at that depth.
The owned batch path prepares integer input shapers and normalized CLUT nodes at construction.
It evaluates 256-pixel Double blocks, using at most eight workers to claim disjoint 4096-pixel chunks.
Grids above 1,048,576 nodes retain their byte-backed lookup. Sampled inverse curves use an ordinate
index that preserves plateau selection. Terminal pure powers use Accelerate with scalar resolution
at integer rounding boundaries. The owned path quantizes directly from Double. Platform fallback quantizes the Float result.
For caller-owned tiles use `convert(_:layout:into:precision:)` on the cached conversion.
Pass disjoint, aligned raw buffers, the source layout from `inputLayout(precision:)`, and the
destination precision (`.uInt8`, `.uInt16`, or `.float32`). Capacity is checked before writing.
Concurrent callers share immutable stages and each provides its own output storage.

Version 1 also fixes the ordering of these stages and ISO estimation using the selected profile legs.
A numerical change requires a new policy or black point mode and before/after fixtures.

### ISO black point compensation

`ICCBlackPoint` estimates source black from the darkest candidate device vertex, or the perceptual
separation of PCS black in an output-capable CMYK profile. It measures that color with the requested intent.
For a LUT destination it samples 256 Lab levels through the requested reverse leg and the relative forward
leg, makes the result monotone and tests its midrange. A straight relative ramp uses the initial estimate.
Other valid ramps use the positive-gradient zero of the normalized shadow fit. Invalid or undersampled
ramps use zero. The result drives a neutral scale and offset in XYZ that maps the two black luminances
and fixes D50. Absolute intent bypasses compensation. When the profile stages need ColorSync, the same
estimator uses unadjusted platform legs and PrismColor applies the PCS map once.

The tag layouts and gray/RGB models follow [ICC.1 clauses 8, 10 and Annex F](https://archive.color.org/specification/ICC.1-2022-05.pdf).
The black estimate and map follow [ISO 18619](https://www.iso.org/standard/63033.html) and the
[ICC's public algorithm text](https://archive.color.org/files/BlackPointCompensation.pdf).

## Owned encodings

`RGBEncoding` scales the matrix of primary XYZ columns to match the declared white. Its public PCS
matrices Bradford-adapt to ICC D50 (0.9642, 1, 0.8249). Analytic conversions also support CAT02 and
CAT16. `GrayEncoding` maps relative luminance along the D50 neutral axis.
See [Chromatic adaptation](video.md#chromatic-adaptation) for the endpoint selection rule.
`EncodingConversion` decodes the nominal sample range, converts linear primaries and luminance units, then
encodes the destination range. Use the Double SIMD overload for reference values, the packed Float or
Float SIMD batch for processing, and `transformPlan()` for the GPU. Gray occupies the first SIMD lane.
Reference-white magnitude scales unit linear light. PQ decodes directly to cd/m². The source and destination
must share scene/display reference and unit kind. Exposure, scene-to-display rendering and tone mapping
are explicit caller decisions.

`TransferFunction.evaluate` defines the per-channel equations once for Double, Float and Metal expressions.
Gamma and sRGB reflect through zero for extended samples. The camera/HDR equations follow their
published domains. BT.709 also covers BT.2020's 10-bit camera coefficients. BT.2020's 12-bit coefficients
have a separate case. HLG decodes to relative scene light. Use `HLGDisplay` or the `.hlgDisplay` plan
stage for the zero-black BT.2020 OOTF with a specified peak and system gamma. It uses all three channels
to compute luminance. PQ's linear scale has a peak of 10,000 cd/m².

The RGB and gray writer emits ICC v4 normalized relative-PCS profiles with a fixed header date,
sorted tags, big-endian fields and caller-owned Unicode description and copyright. Expressible analytic
curves use ICC parametric tags. Independent channel tables can be supplied as exact UInt16 entries.
The analytic writer rejects transfers that have no exact parametric ICC representation, including PQ,
HLG and V-Log. HDR reference luminance, the HLG OOTF and extended-range behavior remain properties
of the typed encoding. Digest fixtures freeze the generated RGB and gray byte layouts.

The mathematical definitions are ICC.1:2022 Table 68, IEC 61966-2-1, ITU-R BT.709-6 and BT.2020-2,
SMPTE ST 2084, ITU-R BT.2100 Tables 4–5, and Panasonic's V-Log/V-Gamut Reference Manual.
[ICC specification](https://www.color.org/specifications/ICC.1-2022-05.pdf),
[ICC Bradford note](https://www.color.org/chadtag/),
[W3C reference RGB matrices](https://www.w3.org/TR/css-color-4/#color-conversion-code),
[BT.2100](https://www.itu.int/rec/R-REC-BT.2100-3-202502-I/en),
[V-Log definition](https://content.connect.panasonic.com/jp-ja/fai/file/73781).

## Plans and Metal

`ColorConversion.inspectPlan()` selects owned stages or reads full conversion data for a linked ColorSync
transform. `.unsupported(reason)` carries the diagnostic and has a nil `plan`. The ColorSync reader
checks keys, channel counts, curve parameters, table lengths and matrix flags.
`LookupTable` stores a grid per input dimension with the last input varying fastest and contiguous native UInt16
output tuples. `TransformPlan` validates stage parameters and channel widths. `MetalProgram` generates
device-independent MSL and host data. Its emitter enforces a combined coefficient cap of 16,777,216
floats (64 MiB).

`MetalTables(program, device:)` allocates the RGBA16Unorm 3D texture and Float coefficient buffer.
`bind(to:)` binds them at texture 2 and buffer 0. `MetalResources(program, device:options:)` also compiles
the sample and display pipelines. Its default `options: nil` uses Metal defaults.
`PipelineCache` compiles compute pipelines asynchronously on a device, keyed by source, function,
compile options and device identity. Both `PipelineRequest` initializers default to
`VideoUniforms.compileOptions()`, which selects safe math and fast floating-point functions. Pass
the intended compile options explicitly when matching a separately compiled ICC pipeline.
See [GPU runtime](video.md#gpu-runtime) and [Fused kernel cache](video.md#fused-kernel-cache).

Keep a CPU conversion path for unsupported plans, host compilation errors and Metal resource errors.

`MetalStageEmitter` (`PrismColorMetal/MetalStageEmitter.swift`) emits the statements for one stage at a
time and collects the stage's host data: sampled curves and multilinear tables in `coefficients` (bound
as `curves`), and one uniform four-input ink table in `table`. Standalone calls check lane indices (0…3),
channel map width (1…4) and sampled curve length (2…65,536) before changing the emitter. Forward samples
must be finite. `TransformPlan` also checks indices against the width of the preceding stage.
Both Metal paths require the HLG peak to remain positive and finite as a Float and the derived exponent
to fit a finite Float. The CPU keeps its Double range.
`MetalProgram` concatenates its statements
into `applyStages` inside the `convertSamples` and `cmykDisplay` kernels. `MetalEmitterTests` freezes the
SHA-256 of the generated source and host data for a corpus covering every stage form and the system ICC
display plans, so a change to emitted code shows as a failing test. To fuse a plan into an app's own
kernel, include `MetalProgram.helperSource` and `program.function(named:)`, which declares
`float4 name(float4 v, texture3d<float> table, device const float* curves)`, and bind the tables as
`MetalResources.bindTables` does.

`MetalTables.update(from:)` copies a program's coefficients and any ink table into the existing shared Metal
resources; `sharesKernel(with:)` compares the program's coefficient count, ink grid and MSL source with the program
the tables were made for, and a mismatch throws `MetalTables.UpdateError` before either resource is written. The
buffers are shared storage, so the caller allocates one table set per frame slot, releases a slot only after every
command buffer that reads it completes, and finishes an update before submitting new GPU reads. An update costs
about a microsecond and allocates nothing.

Video rendering and look stages (`.gamutCompress`, `.aces2Output`, `.bt2390ToneMap`, `.filmicView`,
`.floatLookup`, `.cdl`, `.clfLog`, `.clfExponent`, `.primaryGrade`, `.liftGammaGain`, `.toneCurves`,
`.hueCurves`, `.qualifiedGrade`, `.chromaKey`, `.spillSuppress`, `.broadcastLegalize`) carry a Core value conforming to the package protocol `AnalyticStage`
(`AnalyticStage.swift`), which defines the stage once: `validate()`, which `TransformPlan` calls, the CPU
`Double` reference `evaluate(_:)`, and `metalStatements(base:)`, the Metal statements on `v.xyz` with any host
data they read from `curves`. `MetalStageEmitter` appends that data to the coefficient buffer. A stage that also
produces a matte (`.chromaKey`, and `.qualifiedGrade` with `exportsMatte`) conforms to `MatteStage`: a non-nil `matte(_:)` replaces lane 3 in the CPU reference and its
Metal statements then write `v.w` (nil leaves lane 3 alone); `FusedVideoKernel`'s `VideoMatteOutput` says how lane 3 combines with the source alpha
(`.sourceAlpha`, the default, ignores it; `.replace`, `.multiply` and `.screen` write it, see [Alpha](video.md#alpha)). These stages run in the fused kernel. See [Display rendering](rendering.md), [Looks and grading](looks.md) and
[GPU scope kernels](scopes.md#gpu-scope-kernels).

`TransformPlan.referenceEvaluate(_:)` (package access, `TransformPlanReference.swift`) is the CPU `Double`
reference for the analytic stages video plans use, with `MetalProgram`'s lane rules. Sampled curves
clamp an infinity to the corresponding edge and pass NaN through. Metal `.v1` maps a NaN input
to the first sample. Use `VideoMath.v2.metalProgram(_:)`, `VideoMath.v2.metalStageEmitter()` or the
[versioned video kernels](video.md#behavior-version) to preserve that lane like the CPU. Compile with `VideoUniforms.compileOptions()` for safe math.
ICC table, inverse ICC
curves, Lab and ink stages have their own references and throw here.
See [SceneBridge](video.md#icc-assets-in-scene-linear-working-spaces)
for an ICC source in a scene pipeline.

For owned CMYK, gray or RGB display, make a conversion to the system Display P3 profile with
`.prismV1` and the chosen intent and compensation. Call
`inspectPlan(linearDisplayP3: true)` and compile and bind the resulting plan as below.
The plan reads the same selected ICC tags and PCS map as the Double evaluator. It stops before
destination TRC clipping, preserving out-of-gamut linear RGB. Identity and unit-power source
curves also pass signed and above-one linear input through for display. ICC CLUT stages use Float weights
on every axis. `ICCConversion.linearRGB(_:)` returns the corresponding Double reference.
The display kernel takes associated source channels at texture 0 (gray in red) and coverage at 1.
A linked system Display P3 self-conversion, which ColorSync collapses to no stage data, decodes the profile's
validated ICC TRCs directly in both the linear plan and the CPU reference; identical endpoints make every intent
and black point mode the identity. A linked gray XYZ-PCS profile to linear Display P3, including system Generic
Gray and Generic Gray Gamma 2.2, expands its decoded gray lane through ColorSync's one-input, three-output affine
matrix (`OneChannelInputMatrix`). Plan inspection accepts it only as five stages: one signed parametric gray
decoder, an uncompensated matrix with every row `[1, 0, 0, 0]`, and the three Display P3 output curves.

Chroma builds the accelerated associated ink composite only when the preview selects an owned route.

```swift
do {
    guard case .owned = preview.route else { throw ColorError("Expected an owned display conversion.") }
    let plan: TransformPlan
    switch preview.inspectPlan(linearDisplayP3: true) {
    case .recognized(let recognized):
        plan = recognized
    case .unsupported(let reason):
        throw ColorError(reason)
    }
    let program = try MetalProgram(plan)
    let kernel = try MetalResources(program, device: device)
    encoder.setComputePipelineState(kernel.display)
    kernel.bindTables(to: encoder)
    encoder.setTexture(associatedInks, index: 0)
    encoder.setTexture(coverage, index: 1)
    encoder.setTexture(linearOutput, index: 3)
} catch {
    // Surface the diagnostic and use the CPU conversion.
}
```

Dispatch exactly one thread per output pixel. The display kernel unassociates by coverage, runs the
linear-output plan and reassociates. Linear output requires the system Display P3 destination digest.
For linked ColorSync data the reader also checks the terminal P3 curves before removing them, and requires
normalized input for CMYK. The device-independent compiler can reorder a uniform four-input, three-output
table into a trilinearly filtered Metal volume and mix adjacent K slices. Other supported tables use
multilinear interpolation. Metal accepts up to four input and output channels and 32 MiB per LUT.

For straight packed float4 buffers, bind the `samples` pipeline, the same tables, input at buffer 1
and output at buffer 2. Dispatch exactly one thread per sample and read the plan's declared output lanes. Owned ICC display tests compare Float shader output against the
unclipped Double reference at ΔE00 p99 < 0.001 and maximum < 0.005. The associated display test
also covers zero and fractional coverage and RGBA16F rounding, at p99 ≤ 0.07 and maximum ≤ 0.12.
`SoftProofCache.table(separation:preview:gridSize:)` builds an encoded RGB proof table with red
varying fastest, its ink endpoint snap and RGBA16 unorm quantization.

## Verification

Run `swift build` and `swift test`. Also run `swift test -c release` for changes to numerical behavior.
`LegacyTests` compares Float bit patterns to independent ColorSync calls, including integer tile input.
`DisplayTests` exercises the actual Metal device, with random and structured patches checked separately
at ΔE00 p99 ≤ 0.5 and maximum ≤ 1. ColorSync's conversion through generated profiles is compared with the
Double reference on a 9³ RGB grid. The allowed encoded-channel error is 0.0005, which accommodates
ICC signed-15.16 coefficient quantization near the sRGB toe and the CMM's Float arithmetic.

## Paper white on separation

`ConversionOptions.paperWhite` defaults to `.profile`. The `.prismV1` policy preserves
the press separation at exact RGB or gray white, including any residual ink. Select `.zeroInk` to
map full-scale additive white to four zero inks for all intents and compensation modes, on either
CPU backend and in recognized Metal plans. The comparison uses all original color channels before
transfer or quantization. Near-white samples retain the profile separation. Chroma selects `.zeroInk`
only for relative colorimetric RGB or gray separation to CMYK. The independent relative-colorimetric
rule for converting unprinted CMYK to additive white still applies.

## App integration

Inspect `ColorError.reason` for typed profile validation, transform construction and packed conversion
failures. `message` and `localizedDescription` carry the diagnostic. Inconsistent CoreGraphics and
header color models carry both values. Client errors made with the message-only initializer have
reason `.unspecified`.

`InstalledProfile.all(_:discovery:)` with `.colorSyncOnly` limits results to the canonical
system, local, user and network ColorSync profile directories. The default, `.systemListed`, also
returns profiles in folders that applications register with macOS.

`TaggedPresentation.probe` compares a layer tag against the owned relative Display P3 conversion
with ISO black point compensation. The defaults permit absolute linear channel error of 0.000025 at
levels through 1/32 and 0.00025 across all sampled levels. It checks display matrix/TRC RGB profiles,
requires the stricter tag and curve allowlist for embedded profiles, and returns both maximum errors.
Supply the actual named CoreGraphics space only for an exact system profile match.

`ColorConversion.linearDisplayP3(_:)` evaluates the prepared transform's extended linear P3 reference.
The owned evaluator stops before destination encoding. Linked ColorSync transforms undo the terminal
P3 curves on their Float result. Split platform stages do not expose a linear reference.

Pass `.none` as `inkSnap` to the proof table or cache to preserve bounded press codes near zero and one.
The default snaps at 0.0005 and 0.9995. The cache keys the endpoint policy.

## Device channels and D50 Lab

Prepare `LabConversion(profile:direction:options:)` with `.deviceToLab` or `.labToDevice` and an RGB,
gray or CMYK profile. The defaults select relative colorimetric intent, compensation off and ColorSync.
Set an ICC policy to request owned evaluation and read `route` for the selected backend. The cache keys
the literal Lab endpoint separately from generic profile-to-profile conversions. With an owned policy, the
Lab side is a literal D50 PCS leg with zero black and D50 media white. Absolute intent uses the same
media-white adjustment as the ordinary evaluator. ISO maps to or from Lab's zero black, so the two maps
compose through Lab. The direct ColorSync modes retain their Lab-endpoint rules. Pair-specific behavior,
including the `.prismV1` Lab-PCS to XYZ-PCS floor and the CMYK-to-additive paper-white
shortcut, belongs to the direct device pair. Reverse CMYK separation can choose different inks for the same Lab.

The scalar API uses Double with leading device channels and literal L*, a*, b* on the Lab side.
The owned path permits signed and super-white samples on unit linear shapers. The profile's nonlinear
shapers and LUT stages retain their nominal domains. Platform paths carry Float precision. Packed
Float32 uses the same coordinates. The UInt8 and host-endian UInt16 paths require a `LabEncoding`.
Straight color values are tightly interleaved, with byte order, planar layout and alpha handled by
the caller. `inspectPlan()` returns owned plans for straight Float samples with literal L*, a*, b* in
the Lab lanes. Platform routes return `.unsupported`.

| Lab encoding | L* at 100, 8 / 16 bit | a*/b* code, 8 / 16 bit |
| --- | --- | --- |
| `tiffCIELab` (photometric 8) | 255 / 65535 | Signed a* / signed a* × 256 |
| `tiffICCLab` (photometric 9, legacy ICC PCS) | 255 / 65280 | a* + 128 / a* × 256 + 32768 |
| `iccPCS` (ICC v4 full-range PCS) | 255 / 65535 | a* + 128 / (a* + 128) × 257 |
| `psd` (PSD/PSB image channels) | 255 / 65535 | a* + 128 / (a* + 128) × 65535 / 256 |

The same chroma rule applies to b*. TIFF signed chroma is represented by its unsigned bit pattern.
Legacy ICCLab L* above nominal white decodes as 100. The integer encoders bound and round each
channel to its representable range. `tiffCIELab` follows TIFF 6.0 Section 23, with eight fractional chroma
bits at 16 bits. `tiffICCLab` and `iccPCS` follow
[ICC.1](https://archive.color.org/specification/ICC.1-2022-05.pdf): the legacy 16-bit PCS encoding and Annex A.
`psd` is how Chroma opens and saves Lab documents as PSD and PSB, with the Lab color mode and sample depths of the
[PSD file format](https://www.adobe.com/devnet-apps/photoshop/fileformatashtml/).

`Colorimetry.deltaE76` and `Colorimetry.deltaE2000` measure distance between literal Lab samples.
The CIEDE2000 test uses the [published Sharma, Wu and Dalal test pairs](https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/).

## Profile transfer curves

`ProfileTransferCurves.resolve` returns independent shapers for matrix RGB and TRC gray, or a typed
unavailability reason. An overriding LUT or multi-process tag prevents independent curve access.
The operations work in the profile's own primaries or gray axis without a primary conversion.
Gray with a Lab PCS uses the neutral L* to luminance relation in addition to its TRC. A linear
XYZ shaper passes signed and super-white values in both directions. Other input codes use the
nominal range, and inverse operations use the original curve's attainable ordinate range.

Resolution eagerly prepares a 65,536-entry Float32 table per distinct shaper and derives its UInt8 table.
Resolve once per profile and reuse the result. Use `decodeTable(channel:depth:)` for code-indexed access
or `plan(_:)` for a Metal transform plan. Integer output rounds the normalized device code. Packed APIs
take tightly interleaved straight color with alpha separate and reject incomplete pixels. Packed Float32
calls substitute zero for nonfinite input. Scalar calls throw for nonfinite input. Calls above 8,192 pixels
use disjoint 4,096-pixel blocks and up to eight workers.
Independent linear-light operations preserve the original power branch and black ordinate when
fixed-point rounding produces a downward step at a parametric join. They lower the linear branch
slope just enough to meet the power branch. Plateaus preserve their ordinate. Their inverse picks
a canonical code, so multiple codes sharing one ordinate cannot all round trip. ICC conversions
retain the profile's original tags and their existing evaluation behavior.
