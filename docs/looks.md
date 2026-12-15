# Looks and grading

Apply look stages to straight RGB in their declared input units. [ColorPipeline](rendering.md#colorpipeline)
places them between the working space and the view transform. See [Plans and Metal](architecture.md#plans-and-metal)
for the shared CPU and GPU stage contract.

## Float lookup tables

`FloatLookupTable` (`PrismColorCore/FloatLookupTable.swift`, stage `.floatLookup`) applies a Float32 shaper,
a Float32 RGB cube, or both in that order, on straight RGB in the table's declared input units. `Shaper` holds
2 to 65,536 equally spaced RGB tuples with a shared knot count and an input domain per channel. `Cube` holds
2 to 129 entries per axis with red varying fastest: `(r, g, b)` is at `r + N·(g + N·b)`, as in the Cube
LUT Specification §7.2.

Each table defaults to a [0, 1] domain per channel and clamps inputs to its declared domain. Finite
outputs may fall below zero or above one. The shaper's output feeds the cube. Infinities clamp to the
corresponding edge. NaN propagates in its shaper channel and makes all three cube outputs NaN.
Construction checks counts, finite samples, finite and strictly increasing domain bounds, and the
16,777,216-float `curves` limit for the combined samples.

For each axis with `n` knots, `u = ((clamp(x, lo, hi) − lo) / (hi − lo)) · (n − 1)`, `i = min(Int(u), n − 2)`,
`f = u − i`; the upper edge uses the last cell with `f = 1`. In `.v1` the shaper interpolates linearly. The
cube is `.trilinear` (default) or `.tetrahedral`. Trilinear blends along red, then green, then blue.
Tetrahedral visits the axes in descending fraction order (ties red, then green, then blue) and blends
`(1 − a)·V000 + (a − b)·E + (b − c)·F + c·V111`, with `E` one step along the first axis and `F` one more step
along the second ([Academy CLF v3, Appendix A](https://docs.acescentral.com/clf/specification/#appendix-a-interpolation)).

`apply(_:behavior:)` evaluates one sample in `Double`. Its Float32 batch form evaluates in `Double` and rounds
to Float32. `FloatLookupTableTests` freezes both cube methods, the shaper and their composition.

The fused Metal plan evaluates the shaper and cube in `Float` (`FloatLookupTableShader.swift`) and keeps alpha
bit for bit. `MetalStageEmitter` appends three consecutive RGB scalars per entry to `curves`, shaper knots
first and red-fastest cube vertices second; domains, grid sizes and offsets are shader constants (the uber kernel
reads them at run time), and the
emitted statements stay under 3,000 bytes at any grid size. `TetrahedralLUTTests` checks both interpolators
through 129³ against the `Double` reference: grid points reproduce the stored values exactly, the cube alone
is within 6e-6 relative, and a production-shaped table (a 4,096-knot log2 shaper over 16 stops into a smooth
33³ look) is within 0.01 of a 12-bit code value (0.004 measured). Random cubes with extreme slopes amplify the
shaper's `Float` rounding far more (up to 2% relative), so a table's slope sets its GPU precision.

## Cube LUT interchange

`CubeLUT` (`PrismColorCore/CubeLUT.swift`) reads `.cube` text or bytes and writes ASCII text with LF
endings. It stores straight RGB as Float32 triples. A file holds a 1D table of 2 to 65,536 knots, a 3D grid
of 2 to 129 knots per axis, or both; in a combined file the 1D rows come first. The cube stores red fastest,
with `(r, g, b)` at `r + N·(g + N·b)`
(Cube LUT Specification 1.0, §§5–7).

`TITLE` is optional. `DOMAIN_MIN` and `DOMAIN_MAX` give per-channel bounds for the first table, defaulting to
zero and one. `LUT_1D_INPUT_RANGE` and `LUT_3D_INPUT_RANGE` give scalar bounds for their stages
([DaVinci Resolve LUT developer documentation, §§1–4](https://github.com/thatcherfreeman/resolve-scripts/blob/main/Documentation/lut_documentation.txt)).
A stage accepts one form of domain declaration; a combined table can pair a per-channel shaper domain with a
scalar cube domain. Comments, blank lines, tabs, CRLF and a UTF-8 BOM are accepted.

Input is limited to 128 MiB, enough for the largest combined table in round-trip decimal, and 250 bytes per
line. Parsing checks every header and domain before collecting rows, and requires exactly the declared number
of rows of three finite values; samples may be negative or above one. Unknown, repeated or late keywords,
NaN, infinity, Float32 overflow and hexadecimal numbers are rejected. `ParseError` carries the issue and the
one-based line. `encodedText()` and `encodedData()` write locale-independent shortest round-trip decimal, so
Float32 bits survive a write and read, signed zero and subnormals included. `CubeLUTTests` freezes a 1D, a 3D
and a combined file and runs byte flips and truncations of a valid file.

## ASC Color Decision List

`CDLParameters` (`PrismColorCore/CDL.swift`, stage `.cdl`) applies slope, offset and power per channel, then
saturation with Rec.709 luma weights on the resulting RGB, as the ASC CDL v1.2 forward equations define them
(stated in the [Academy CLF specification, ASC_CDL](https://docs.acescentral.com/clf/specification/#asc_cdl)).
It takes straight RGB in the caller's chosen encoding and preserves alpha. `evaluate` and `evaluateFloat` share
the equations emitted for Metal; the default behavior is `.v1`.

`.clamped` clamps slope-plus-offset to [0, 1] before power and clamps again after saturation. `.unclamped`
keeps negative and HDR values: a negative slope-plus-offset bypasses power, and overflow saturates at the
working precision's finite limit, so finite input never gives NaN. The Metal stage reads slope, offset, power (or
its inverse), saturation and identity flags from `curves`; the clamping style and direction select the emitted
equations, so value edits keep the source. Slope and saturation are nonnegative, power
is positive, and every coefficient must convert to a finite `Float`. On the device the clamped form stays within
0.001 of a 10-bit code value and the unclamped form within 1.5e-5 relative of the `Double` reference.

`CDLDocument.read(_:style:behavior:)` reads UTF-8 `.cc`, `.ccc` and `.cdl` XML with inline corrections and keeps
IDs, description scope and correction order. `xmlData()` writes coefficients and metadata as UTF-8. The XML
describes the forward correction only, so a `CDLDocument` rejects inverse corrections.
On read, corrections are forward and the caller supplies the clamping style and behavior version.
Slope, Offset and Power each take three numbers. Saturation takes one. XML spaces, tabs and line breaks
may surround or separate the numbers, including indentation before a closing tag.
Use a CLF `ASC_CDL` node to declare an inverse in the file. A document is limited to 4 MiB,
4,096 corrections, 65,536 elements and five levels of nesting. The reader rejects document type
declarations and disables external entity resolution. `CDLTests` freezes worked values for both forms
and both clamp points.

## Common LUT Format

`CLFProcessList` (`PrismColorCore/CLF.swift`) reads an Academy Common LUT Format v3.0 document
([specification](https://docs.acescentral.com/clf/specification/)) into a validated model; `LUTPlans.swift`
compiles that model into plan stages. `init(data:)`, `init(xml:)` and `init(contentsOf:)` throw `CLFError`, whose
`kind` names the rule, with the element and the line `XMLParser` reported.

The model keeps the `ProcessList` attributes, its `Description`, `InputDescriptor` and `OutputDescriptor` text
with any `xml:lang`, the `Info` element as a free-form `CLFMetadata` tree, and the process nodes in order. Each
`CLFNode` keeps `id`, `name`, `inBitDepth`, `outBitDepth`, its descriptions and one `CLFOperation`: `Matrix` (3×3,
or 3×4 with offsets), `Range`, `LUT1D` (1 or 3 components, `halfDomain`, `rawHalfs` decoded to the half values
they denote), `LUT3D` (trilinear by default or tetrahedral), `Log`, `Exponent` or `ASC_CDL`. Values are `Double`
exactly as written, in the scaling their node's bit depths declare; `CLFBitDepth.scaleFactor` is 2ⁿ − 1 for
integer depths and 1 for float depths. `LUT3D` values stay in file order with blue varying fastest, so the
compiler reorders them for `FloatLookupTable`'s red-fastest layout. Log and Exponent parameters keep an optional
channel; `LogParams` defaults are filled in, and a missing `SOPNode` or `SatNode` resolves to the nominal values.

The reader rejects unknown elements outside `Info`, unknown attributes, missing required attributes and
children, duplicated single elements, text inside container elements, `compCLFversion` newer than 3.0, a node
whose `inBitDepth` differs from the previous `outBitDepth`, duplicate node ids, array counts that disagree with
`dim`, numbers outside a plain decimal grammar or beyond `Double`, non-finite `rawHalfs` values, and every
allowed-value and range rule the specification states. It also rejects Log and Exponent parameters whose
formulas are undefined for every input: a base that is not positive or is 1, zero divisors in the anti-log and
reverse forms, and a camera break whose log argument is not positive.

Before parsing, the reader requires the UTF-8 XML declaration and rejects document type declarations,
entity declarations and undeclared named references, including inside comments and CDATA. The five
predefined named references and XML numeric character references pass preflight.
`CLFLimits` bounds the document (256 MiB), element depth (32), element
count (1,048,576), process nodes (1,024), LUT1D length (65,536), LUT3D grid (129 per axis), array values in a
document (16,777,216, the `curves` limit), text per element (1 MiB) and one number (64 bytes). An `Array`'s
`dim` is checked and its storage reserved before its values are read. `CLFTests` freezes the specification's
examples, a list chaining every node type, and the rejection of malformed input.

## Compiling LUT plans

`CubeLUT.transformPlan(interpolation:behavior:)` (`PrismColorCore/LUTPlans.swift`) compiles a shaper, a cube, or
a shaper followed by a cube into one `.floatLookup` stage with the file's table domains. The Cube LUT specification
names no interpolation; in `.v1` cubes default to trilinear, the `FloatLookupTable` default, and callers may
select tetrahedral.

`CLFProcessList.transformPlan(behavior:)` compiles the nodes in file order. The plan takes straight RGB and
carries alpha through. At either end an integer bit depth's code is represented as the code divided by
`CLFBitDepth.scaleFactor`, and float depths keep their units; bit-depth boundaries scale only, with no
quantization or clipping. Matrix coefficients and offsets, Range endpoints and LUT output samples use their
declared bit-depth scaling; Log, Exponent and ASC CDL parameters use normalized float scaling
([Academy CLF v3 specification](https://docs.acescentral.com/clf/specification/)).

| CLF node | Stages |
| --- | --- |
| `Matrix` | `.matrix`, 3×4 offsets included; adjacent matrices stay separate |
| `Range` | `.matrix` for `noClamp`; a matrix, three `.clampUnit` stages and a matrix for a two-sided clamp; a one-sided clamp passes the unclamped side through exactly and uses the output bound when the written bounds differ by rounding |
| `LUT1D` | `.floatLookup` shaper, linear; one-component tables replicate across RGB; `rawHalfs` supported |
| `LUT3D` | `.floatLookup` cube, reordered from blue-fastest to red-fastest, with the node's interpolation |
| `Log` | `.clfLog`, every style; a channel without its own `LogParams` uses base 2, unit slopes and zero offsets, with no camera toe |
| `Exponent` | `.clfExponent`, every style; a missing channel uses exponent 1 and offset 0; a monCurve with exponent 1 is the identity, and with offset 0 it uses the power leg and the style's mirroring |
| `ASC_CDL` | `.cdl`: `Fwd` and `FwdNoClamp` forward, `Rev` and `RevNoClamp` the inverse (`CDLParameters(…, inverse: true)`), with the matching clamp |

With the default `transformPlan()`, a two-sided Range normalizes its input with a single Float32 scale and offset. On narrow
intervals their rounding errors can be large relative to the entire output. With `VideoMath.v2.transformPlan(for:)`, a nonconstant
two-sided Range with a nonzero lower input uses an extra translation matrix before scaling. The scale
stage accounts for the part of the lower bound lost when rounding the translation to Float32. This
also applies to `noClamp`. For diagonal matrices with offsets, including per-channel LUT domains,
`.v2` likewise translates expanding channels to their zero crossings before scaling. Each extra
matrix counts against the stage budget.

`halfDomain` LUTs, which index by half-float bit pattern, throw `LUTPlanError.unsupportedHalfDomain(node:)`. The
compiler checks the 1,024-stage and 16,777,216-coefficient limits after expansion, and every value's `Float`
range, before building the plan. An inverse CDL needs positive slope and saturation and a representable
reciprocal power. `LUTPlanTests` compares compiled plans with an independent CLF evaluator across all 36
bit-depth pairs and every Log and Exponent style, freezes a chained CLF list, a combined `.cube` under both
interpolations and both inverse CDL styles, and checks the analytic stages on Metal: Log within 0.006 of a 10-bit
code, Exponent within 0.02 of a 12-bit code, and the inverse CDL within 0.001 of a 10-bit code.

## Grading spaces

`GradingSpaces.swift` (`PrismColorCore`) holds the shared math for grading controls, qualifiers and keyers.
Each value takes `behavior:` at construction (default `.v1`) and shares one generic definition across
`Double`, `Float` and MSL. `GradingSpaceConversion` and `LiftGammaGain` expose `evaluate` and
`evaluateFloat`. `ZoneMasks` exposes `weights` and `weightsFloat`. Kernels splice the package-access
`metalStatements` directly. See [Video signal math](video.md#ycbcr-range-and-storage-packing) for ICtCp.

### OKLab and OKLCh

`GradingSpaceConversion(.oklab(_:))` follows Björn Ottosson, "A perceptual color space for image processing"
(bottosson.github.io, 2020): linear RGB → LMS with the publication's combined linear sRGB matrix, an odd cube root
`sign(x)·|x|^(1/3)`, and LMS′ → Lab with its M2. The inverse uses the exact `Double` inverses of those two
matrices; the publication's printed inverses differ from them by up to 9.6e-7 in linear RGB up to 4, as much as
its own code's round trip. `.rec709` is linear sRGB/Rec.709 with a D65 white; `.rec2020` first applies the linear
Rec.2020 → Rec.709 matrix of the engine's D65 `RGBEncoding`s. Negative and above-one linear values give finite
results; the `Float` inverse stays finite to |L|, |a|, |b| = 1e12.

`.oklch(_:)` is the publication's polar form: C = √(a² + b²) and h = atan2(b, a) in degrees, wrapped to [0, 360).
The printed ten-decimal coefficients leave neutrals with b ≈ 3.73e-8·L, so OKLCh reports C = 0 and h = 0 whenever
C ≤ `GradingSpace.oklchNeutralChroma` (1e-6) · |L|. Neutrals therefore have zero chroma and hue 0 in `Double`,
`Float` and Metal.

### Extended-range HSL and HSV

`.hsl` and `.hsv` are the hexcone models (Smith, "Color Gamut Transform Pairs", and Joblove and Greenberg,
"Color Spaces for Computer Graphics", both SIGGRAPH 1978), with hue in degrees in [0, 360). With max, min and
C = max − min of the three channels:

- Hue is the standard hexcone sector formula. The first maximal channel in R, G, B order picks the sector, and
  C = 0 gives hue 0. It holds for any finite channels.
- V = max and L = (max + min)/2, including negative values and values above one.
- HSV saturation is C/|V| and HSL saturation is C/|1 − |2L − 1||. Inside [0, 1] these are the standard
  definitions; above 1 they mean a channel lies outside [0, 1]. Saturation is capped at
  `GradingSpace.saturationLimit` (2^40). Zero chroma gives 0, and positive chroma over a zero denominator
  (V = 0, or L = 0 or 1) gives the cap; saturation there does not invert, and near those points a `Float`
  rounding of the denominator dominates its precision in `.v1`. For HSL, `VideoMath.v2.gradingConversion(.hsl)` evaluates the denominator
  as 2·|L| below 0.5 and 2·|1 − L| otherwise. Both directions and `VideoMath.v2.qualifier(space: .hsl, …)` use the same expression
  on CPU and Metal, preserving the saturation of small positive primaries.
- The inverse accepts any finite hue. With C = S·denominator, each channel is max − C·clamp(min(k, 4 − k), 0, 1),
  where k = (n + H/60) mod 6 and n is 5, 3, 1 for R, G, B. HSV's max is V and HSL's is L + C/2.

### Lift, gamma, gain and offset

`LiftGammaGain` (stage `.liftGammaGain`) applies to a normalized signal where 0 is black and 1 is reference white,
such as a log encoding or display code values. For each channel, combined with its master value:

- Lift L = lift + masterLift, gain G = gain·masterGain, gamma Γ = gamma·masterGamma, offset O = offset + masterOffset.
- t = G·(x + L·(1 − x)), and the output is y = sign(t)·|t|^(1/Γ) + O.

Lift moves black and keeps 1 fixed, gain scales about 0, gamma above 1 raises values between 0 and 1, and offset
adds after the curve. The odd power keeps negative input finite. The defaults (`.identity`: lift 0, gamma 1,
gain 1, offset 0) return finite input exactly in `Double`, `Float` and Metal, in either mode. Each combined value
must be finite in `Double` and `Float`; gamma and its reciprocal must be positive and finite in both.

`mode: .luminancePreserving(weights:)` makes the per-channel values color wheels. It works on the signal's own code
values, so on a log signal the kept quantity is a luma of the log codes rather than scene luminance. With F the
per-channel grade above, M the same equations with the master values alone, and ŵ = w / Σw:

- d = ŵ·(clamp(M, ±H) − clamp(F, ±H)), with H a quarter of the working precision's largest finite value, and the
  output is F + d in every channel.
- The output keeps F's channel differences and has luma ŵ·output = ŵ·M: the wheels move hue and chroma, and the
  master values alone set luma. With per-channel values at identity the wheels equal the master grade exactly.
  Nothing divides by luma, so negative and zero luma stay finite and finite input never gives NaN.
- Weights default to BT.709-6 (0.2126, 0.7152, 0.0722). `LiftGammaGain.luminanceWeights(_:)` derives them from an
  `RGBEncoding`'s primaries and white (AP1 gives 0.2722287, 0.6740818, 0.0536895). Weights must be finite and
  nonnegative with a positive sum.

The Metal stage reads the combined lift, gain, reciprocal gamma and offset per channel (twelve floats), and for the
wheels the master values and normalized weights (seven more), from `curves`; the mode selects the statements, so
value edits keep the source. The power returns its input exactly when the exponent is 1, so identity gamma is
exact on the device. On the device the stage stays within 2e-6 relative of the `Double` reference in both modes,
and wheel luma within 1e-6 (1e-15 in `Double`, 2e-7 in `Float`).

### Zone masks

`ZoneMasks` weighs straight, relative scene-linear RGB:

- Exposure is z = log2(max(Y / midGray, 2^-32)), with Y = w·RGB. The weights w default to BT.709-6
  (0.2126, 0.7152, 0.0722); `rec2020Luminance` gives BT.2020-2 (0.2627, 0.6780, 0.0593). Mid gray defaults to 0.18.
- Each of three transitions rises along the smoothstep 3t² − 2t³, where t = clamp((z − lower)/(upper − lower), 0, 1).
  `.standard` uses −4…−1 stops (shadows → midtones), +1…+3 (midtones → highlights) and +3.5…+5 (highlights → specular).
- `weights` returns (1 − s1, s1 − s2, s2 − s3, s3) for shadows, midtones, highlights and specular. Each weight is in
  [0, 1] and the four sum to 1. Weights are exactly 0 or 1 outside the transitions, and luminance at or below the
  floor, including negative luminance, is all shadow.
- Custom transitions must be finite, non-empty and in increasing order without overlap.

`GradingSpacesTests` (in `PrismColorMetalTests`) checks the publication's code and its XYZ table, frozen `.v1`
fixtures, neutrals, round trips (OKLab within 7.7e-15 relative in `Double` and 3.4e-6 in `Float`; hexcone within
1.7e-15 and 8.1e-7) and finite extremes. Against the `Double` reference, the device and `Float` stay within 1e-5
relative above a 0.1 floor and 2e-6 below it, and hue within 2e-4°; lift/gamma/gain within 2e-6 relative, and
zone weights within 4e-6.

## Primary corrections

`PrimaryGrade` (`PrismColorCore/PrimaryGrade.swift`, stage `.primaryGrade`) applies white balance → exposure →
contrast → saturation → offset to straight RGB in a declared encoding (default linear Rec.2020, identity
controls, `.v1`). Give the grade and its `ColorPipeline.Looks` operation the same encoding. `evaluate` and
`evaluateFloat` are the CPU forms.

1. **White balance**: `M⁻¹ · CAT(source, target) · M`, with `M` the encoding's native RGB → XYZ and `CAT` its
   Bradford, CAT02 or CAT16 transform. The source is the encoding white.
2. **Exposure**: each channel × 2^stops.
3. **Contrast**: scene-linear mode `sign(x) · 2^(log₂ p + c · (log₂|x| − log₂ p))`, which reflects the curve for
   negative light and keeps signed zero (pivot 0.18 by default); code-value mode `p + c · (x − p)`, pivot
   0.4135884024924423 by default, the [ACEScct](https://docs.acescentral.com/encodings/acescct/) code of 0.18 scene
   light. Set the pivot for other log encodings.
4. **Saturation**: `Y + s · (RGB − Y)` with `Y = w · RGB`; the weights default to the encoding's XYZ Y row, and
   supplied weights are normalized to sum to one (luminance in linear light, luma in code values).
5. **Offset**: per channel plus master.

Exposure and white balance assume zero-origin linear light (ACEScg, linear Rec.2020). White balance adapts to a CIE
daylight white from 4,000 to 25,000 K. With t = 1000/T, x = −4.6070t³ + 2.9678t² + 0.09911t + 0.244063 up to
7,000 K and x = −2.0064t³ + 1.9018t² + 0.24748t + 0.237040 above it, and y = −3x² + 2.870x − 0.275
([CIE 015:2018, equations 4.7–4.9](https://www.cie.co.at/publications/colorimetry-4th-edition)). Tint moves the
white 0.001 CIE 1960 (u, v) units per unit along the unit normal to the locus; positive tint raises v. An omitted
temperature, or one equal to the source anchor (6,504 K for D65, 6,000 K for the ACES white), selects the exact
encoding white before tint; other temperatures use the formula, so a white that lies off the locus, such as D65,
steps slightly when the temperature first leaves its anchor. `sourceTemperatureKelvin` sets the anchor and the tint
direction for a custom white.

Exposure, contrast and saturation keep RGB neutrals neutral. Identity controls return finite samples bit for bit
in `Double`, `Float` and Metal, signed zero included; alpha travels separately. The 23 coefficients (white-balance
flag and headroom divisor, the row-major matrix, exposure multiplier, contrast, pivot, log₂ pivot, saturation and
its headroom divisor, luminance weights, combined offsets) travel in `curves`; only the contrast mode changes the
kernel source. Against the `Double` reference, Metal stays within 4e-5 relative above 0.1 and 5e-6 absolute below
it in scene light, and 0.001 of a 10-bit code for encoded values; the daylight whites land within Δu′v′ 1e-7.

## Tone curves

`ToneCurves` (`PrismColorCore/ToneCurves.swift`, stage `.toneCurves`) applies optional curves to straight RGB in the
operation's declared encoding and carries alpha through unchanged: the master curve on each channel, then the red,
green and blue curves, then the luma curve. Add it to a pipeline with
`Look(stages: [.toneCurves(curves)], in: encoding)` in `ColorPipeline.Looks.operations`.

`MonotoneSpline` takes 2 to `GradingCurveLimits.maximumControlPoints` (32) finite control points with strictly
increasing x. Coordinates and tangents must fit in Float32, adjacent x coordinates need a positive normal Float32
spacing, and adjacent y differences must be finite in Float32. In `.v1`, construction computes tangents once in
`Double`: centered three-point tangents inside, one-sided secants at the ends, limited by Fritsch and Carlson's
radius-three method ([Monotone Piecewise Cubic Interpolation, §4](https://doi.org/10.1137/0717021)). Each segment
stays between its two knot ordinates, including where the curve changes direction. The spline passes through every
knot and extends linearly beyond both ends with the end tangent. Curves on y = x return finite input bit for bit in
`Double`, Float32 and Metal.

The luma curve uses Y = w·RGB after the channel curves, with weights defaulting to Rec.709 (0.2126, 0.7152, 0.0722);
custom weights lie in [0, 1] with a positive Float32 sum. At Y ≤ 0 it passes RGB through; at Y > 0 it scales all
channels by f(Y)/Y, preserving chromaticity for a nonzero gain (a zero gain maps to black).

On the GPU each spline is a bounded binary search (at most five bisections). `curves` holds, per spline, an identity
flag and its (x, y, dy/dx) triples, with the luma weights just before the luma spline. Which curves are present and
their point counts are the kernel's structure; moving points or changing weights reuses the cached pipeline.
`ToneCurvesTests` measures Metal within 0.0015 of a 12-bit code of the `Double` reference (budget 0.01) and freezes
`.v1` fixtures.


## Hue curves

`HueCurves` (`PrismColorCore/HueCurves.swift`, stage `.hueCurves`) applies five optional controls in OKLCh
(`behavior: .v1`). It takes straight, relative linear D65 Rec.709 or Rec.2020 RGB, signed and above-one values
included, and carries alpha through. In `ColorPipeline.Looks.operations` use
`Look(stages: [.hueCurves(curves)], in: encoding)` with a linear encoding that matches `curves.primaries`.

The stage converts with `GradingSpaceConversion(.oklab(primaries))`, then C = √(a² + b²) and h = atan2(b, a) in
degrees, wrapped to [0, 360). The controls run in this order, each looking up the current coordinates, with the
weight w computed once from the input:

| Control | Lookup | Adjustment |
| --- | --- | --- |
| `hueVsHue` | h (degrees) | add w · curve(h) to h, wrapped |
| `hueVsSaturation` | adjusted h | multiply C by 1 + w · (curve(h) − 1) |
| `hueVsLuma` | adjusted h | add w · curve(h) to L (OKLab L units) |
| `lumaVsSaturation` | adjusted L | multiply C by max(0, curve(L)) |
| `saturationVsSaturation` | adjusted C / 0.4 | multiply C by max(0, curve(C / 0.4)) |

Chroma-gain knots are nonnegative. The last two curves use `MonotoneSpline` directly and extrapolate linearly
beyond their end knots; the saturation lookup keeps C / 0.4 unbounded.

**Neutrals.** With T = `GradingSpace.oklchNeutralChroma` · |L₀| and U = max(0.0001, 0.001 · |L₀|), hue-indexed
controls leave a sample unchanged at C₀ ≤ T; above it w = t²(3 − 2t) with t = clamp((C₀ − T)/(U − T), 0, 1), full
strength at C₀ ≥ U. The absolute floor on U keeps the fade smooth near black. The conversion back to RGB keeps the
original OKLab opponent coordinates, so the hue gate preserves chroma; only the two non-hue controls scale it. If the
forward or inverse conversion is non-finite, the stage returns the original RGB.

**Periodic splines.** `PeriodicHueSpline` takes 2 to 32 strictly increasing hue knots in [0, 360). With the knots
extended periodically as Pᵢ (each copy shifted by a multiple of 360°), n points and m = ⌊n / 2⌋, two
`MonotoneSpline` windows span P₋₁…Pₘ₊₂ and Pₘ₋₁…Pₙ₊₂. On [x₀, x₁] a smoothstep blends from the second window,
evaluated one turn ahead, to the first; on [xₘ, xₘ₊₁] it blends back. The smoothstep has zero slope at its ends,
so the joins and the 0°/360° seam are continuous in value and slope. The original and shifted knots must meet the
spline's Float32 spacing and finiteness rules.

When every shift and offset ordinate is 0 and every gain is 1, the stage skips the round trip and returns finite
RGB bit for bit. `curves` holds that identity flag, then per present periodic control two packed spline records
and per present non-periodic control one, each an identity flag and its (x, y, dy/dx) triples. Curve presence,
point counts and primaries are the fused kernel's structure (the uber kernel reads the point counts at run time);
moving knots or editing ordinates reuses the cached pipeline. On the device the stage stays within 4e-4 relative of the `Double` reference above a linear RGB magnitude
of 0.1 and 5e-6 absolute below it (1.7e-4 and 1.5e-6 measured: the OKLCh round trip's cube roots and trigonometry
in `Float`). `HueCurvesTests` covers the periodic joins, neutral bypass, signed near-black and frozen `.v1` fixtures.

## Baking a look

`BakedLUT` (`PrismColorCore/LUTBake.swift`) samples a three-channel `TransformPlan`, typically `ColorPipeline.plan`,
on the CPU `Double` reference into a `FloatLookupTable`: an equally spaced cube of 2 to 129 points per axis,
preceded by a shaper for scene-linear input. The input rule says how the table addresses its input:

- `.codeValues`: code values in [0, 1], such as camera log or display codes. No shaper; the cube's domain is
  [0, 1] and node `j` samples the plan at `j / (N − 1)`.
- `.sceneLinear(LogShaper)`: a log2 shaper maps [0.18 · 2^−stopsBelow, 0.18 · 2^stopsAbove] onto [0, 1]. Its knots
  are equally spaced in linear light, like every float shaper's, and store
  `(log2(x / 0.18) + stopsBelow) / (stopsBelow + stopsAbove)`, with the end knots exactly 0 and 1. The default spans
  12 stops below and 10 above (4.39e-5 to 184.32) with 65,536 knots. Each cube node samples the plan at the linear
  value the stored shaper maps to that node, so the table reproduces the plan at every node.

Inputs outside the domain clamp to its edges, so scene-linear values below the lower edge, zero and negative values
included, take the output there; alpha passes through. `LUTBakeError` rejects a grid outside 2…129, invalid shaper
stops (0…64 each, positive total) or knot counts (2…65,536), a plan that does not take and return three channels,
and stages the CPU reference cannot evaluate, including intermediate maps wider than four lanes.
Validation precedes lattice allocation. A nonfinite Float32 output also fails the bake, naming the first
failing lattice point in red-fastest order. A bake evaluates N³ points
(2,146,689 at 129³), one blue plane per `DispatchQueue.concurrentPerform` work item, with a result that does not
depend on scheduling; in a release build on an 8-core M1 Pro the ACES 2.0 preset bakes 65³ in 0.5 s and 129³ in 4 s.

`CubeLUT(lookupTable:title:)` writes the shaper as the 1D table and the cube as the 3D table with their domains.
`.cube` names no interpolation, so readers pass the table's to `transformPlan(interpolation:)`. A per-channel cube
domain after a shaper cannot be written in the combined form and throws `.unrepresentableCubeDomain`; baked tables
always convert. A baked table read back from `.cube` compiles to the same plan exactly.

**Accuracy.** A lattice cannot follow an output whose slope is unbounded. Outside the display gamut the BT.1886 and
PQ encodes are steep where a channel crosses zero, so saturated colors carry most of the error.
`LUTBakeTests` budgets every preset, source, display and grid in clipped 12-bit codes over full-domain, natural and
near-neutral inputs: ACES from S-Log3 to Rec.709 on 65³ stays within 13 codes on near-neutrals and 44 on natural
colors (tetrahedral interpolation is 10–40% closer than trilinear). With display gamut mapping
([Display rendering](rendering.md#display-gamut-mapping)) the wide-gamut preset to Rec.709 has a natural p99 of
16–74 codes, in the ACES preset's range; its largest S-Log3 errors are magentas where Prism Filmic puts BT.2020
green at exactly zero, so Rec.709 green stays near the steep start of the encode. The wide-gamut preset to PQ
keeps BT.2020 and has no display gamut mapping; S-Log3 natural colors there reach 62–98 codes p99.

## Writing CLF

`CLFProcessList.encodedXML()` and `encodedData()` (`PrismColorCore/CLFWriter.swift`) write a model as an Academy CLF
v3.0 document that `init(data:)` reads back to an equal model, for every node type. The document starts with the
UTF-8 declaration, uses LF line endings, and writes the `ProcessList` attributes, its descriptions,
`InputDescriptor`, `OutputDescriptor`, `Info` and the nodes in order; no namespace is declared, as in the
specification's examples. `Double` values use shortest round-trip decimal, signed zero and subnormals included;
`rawHalfs` values are the integer bit patterns of their half floats. Text escapes `&`, `<` and `>`; attributes also
escape `"`, and tab, LF and CR become character references. `Info` and its children are written without added white
space, so their text is exact. The writer throws `CLFError` for characters XML 1.0 excludes, invalid metadata names,
non-finite numbers, `rawHalfs` values that are not finite half floats, and array counts that disagree with a node's
dimensions. Export enforces `CLFLimits` for element count, document bytes and per-element text. Text counts
decoded UTF-8 bytes before escaping, including indentation and line endings in the containing element.
The model does not keep the `ProcessList`'s own `xmlns` or `xml:lang`, so they do not survive a read and
write.

`CLFProcessList(lookupTable:id:name:descriptions:inputDescriptor:outputDescriptor:)` and `BakedLUT.clfProcessList(…)`
build a `32f` process list from a float table: for a domain other than [0, 1] a clamping `Range` (or a `Matrix` and a
clamping `Range` for per-channel domains), since the specification leaves out-of-domain LUT input unspecified; a
three-component `LUT1D` for the shaper; the cube's domain map; and a blue-fastest `LUT3D` with the table's
interpolation. Samples are stored as their shortest Float32 decimal when that converts back to the same bits, so the
compiled samples equal the table's: a code-value bake's CLF plan matches the table exactly, and a scene-linear bake's
agrees to the Float32 rounding of its `Range` (under 1e-4 of a 12-bit code).

## Qualifiers

`Qualifier` (`PrismColorCore/Qualifier.swift`) computes a per-pixel matte in [0, 1] from hue, saturation and luma
windows in one grading space, chosen at construction: `.oklch(primaries)` reads OKLCh h (degrees), C and L from
linear light; `.hsl` reads extended-range hexcone H, S and L from code values ([Grading spaces](#grading-spaces)).
Each axis is optional; which axes are enabled is part of the kernel's structure.

- **Window.** With distance d = |x − c| (on the hue axis min(|h − c|, 360 − |h − c|), so windows wrap across
  0°/360° and any finite center wraps to [0, 360)), half-width k = width/2 and softness s ≥ 0, the weight is 1 for
  d ≤ k, 0 for d ≥ k + s, and 1 − (3t² − 2t³) with t = (d − k)/s between. Softness 0 is a hard edge with d = k inside.
- **Neutrals.** Hue is undefined at neutrals, so below `neutralSaturation` σₙ (OKLCh chroma 0.02, HSL saturation
  0.05 by default) the hue weight is n + (3u² − 2u³)(w − n), u = σ/σₙ, with n = `neutralHueWeight` (default 0, so
  neutrals sit outside every hue window) and σ the space's C or S. A neutral, including an OKLCh color below
  `GradingSpace.oklchNeutralChroma`, gets exactly n; from σₙ on the hue weight is the window weight.
- **Combine.** The matte is the product of the enabled weights clamped to [0, 1] (1 with no axis), then 1 − m when
  `invert` is set, then m^(1/γ) for 0 < m < 1. 0 and 1 stay exact; γ > 1 widens the partial selection. A NaN
  coordinate passes its axis, so finite input never gives NaN.

`QualifiedGrade` (stage `.qualifiedGrade`) applies up to `maximumStages` (8) inner stages — `.primaryGrade`,
`.liftGammaGain`, `.toneCurves`, `.cdl`, `.hueCurves`, each validated and on the qualifier's behavior version, never
another `.qualifiedGrade` — and blends with the matte m of the input x: each channel is x for m ≤ 0, the inner result
g(x) for m ≥ 1, and x + m·(g(x) − x), limited to the precision's finite range, between. A qualifier that selects
everything gives the inner grade exactly, and m = 0 returns the input exactly. With `exportsMatte` the stage is a
`MatteStage` and writes m to lane 3; otherwise lane 3 passes through. Matte combine, invert and gamma are per-pixel;
blur, erode, dilate and other neighborhood operations belong to the app.

`curves` holds the qualifier's 13 values (hue center, half-width and softness, neutral saturation and hue weight,
saturation and luma center, half-width and softness, invert, 1/γ), then each inner stage's values at its own offset.
The space, the enabled axes, `exportsMatte` and the inner stages' structure select the kernel source; value edits,
`invert` and gamma included, reuse the cached pipeline. Against the `Double` reference the device stays within 3e-5
relative above 0.1 and 2e-6 absolute below it on linear light (OKLCh), 0.002 of a 10-bit code on code values (HSL),
and the matte within 5e-5 (OKLCh, set by the neutral fade's slope against `Float` chroma error) and 1e-5 (HSL).
`QualifierTests` freezes `.v1` fixtures.

## Keying and spill suppression

`ChromaKey` (stage `.chromaKey`) and `SpillSuppression` (stage `.spillSuppress`) in `PrismColorCore/Keying.swift`
work around a key color given as straight RGB in the operation's encoding: a green or blue screen or any other color
whose chroma length |k − mean(k)| is at least 0.001, with components of magnitude at most 1e6. Both are PrismColor's
own definitions.

- **Key axis.** With k_c = k − mean(k)·(1, 1, 1), the key axis is u = k_c/|k_c| and the cross axis w = n × u with
  n = (1, 1, 1)/√3. A color c has key coordinate a = c·u and cross coordinate b = c·w, evaluated from d₁ = R − G and
  d₂ = G − B (v·c = v₀d₁ + (v₀ + v₁)d₂), so a neutral gives exactly a = b = 0 at any level. Each difference is
  limited to ±1e30, which keeps every `Float` product finite.
- **Key strength.** S = (a − |b|/√3)/|k_c|: 1 at the key, exactly 0 at neutrals, positive within 60° of the key's hue
  and negative beyond. For a green key with equal red and blue it is (G − max(R, B))/(k_G − k_R), the classic color
  difference divided by the key's own; other keys get the same rule rotated to their hue.
- **Matte.** With r = 1 − S, clip black c_b (default 0.3) and clip white c_w (default 0.9, c_w > c_b), the matte is
  exactly 0 for r ≤ c_b, exactly 1 for r ≥ c_w, and otherwise t (`.linear`) or 3t² − 2t³ (`.smooth`, the default)
  with t = clamp((r − c_b)/(c_w − c_b), 0, 1), then m^(1/γ) for 0 < m < 1 (γ default 1, as in `Qualifier`). Matte 1
  is foreground and 0 is the key. S scales with RGB, so the keyer runs on code values or linear light; the defaults
  suit code values, where a screen lit to 70% of the key gives r = 0.3 and keys fully. RGB passes through unchanged
  and the matte replaces lane 3.
- **Spill.** The excess is e = a − λ|b|/√3 with limit mix λ ∈ [0, 1] (default 1): 0 limits the key direction to the
  average of the other channels, 1 to their maximum, which leaves the hues 60° away (yellow and cyan for green)
  untouched. A color with e ≤ 0 is returned exactly unchanged. Otherwise c′ = c − σ·e·(u − ρ·(ŵ·u)·(1, 1, 1)),
  limited to the precision's finite range, with strength σ ∈ [0, 1] (default 1), luminance restore ρ ∈ [0, 1]
  (default 1) and the luminance weights normalized to sum to 1 as ŵ (finite, nonnegative, positive sum). Removal
  along u keeps b and the channel mean; the neutral offset restores the fraction ρ of the weighted luminance without
  changing chroma, so at σ = ρ = 1 a key-tinted neutral becomes an exact neutral of the same luminance. The stage is
  meant for linear light with the encoding's luminance row; on code values it restores weighted luma Y′.

Run the keyer before spill suppression so the matte reads the unsuppressed color. `curves` holds the keyer's 9 values
(key axis, scaled cross axis, clip black, clip white, 1/(c_w − c_b), edge, 1/γ) and spill suppression's 7; the source
is the same for all values. Against the `Double` reference the keyer's RGB is bit-exact and its matte within 1e-5;
spill suppression stays within 3e-6 relative above 0.1 and 3e-7 absolute below it on linear light, and 0.002 of a
10-bit code on code values. Finite input never gives NaN. `KeyingTests` freezes `.v1` fixtures.

## Grading in a pipeline

Grade stages join a `ColorPipeline` through `Looks.operations`, each `Look(stages:in:)` in its own encoding; a nil
encoding is the pipeline's grading space, and the pipeline converts between consecutive encodings. A typical ACES
grade runs a `PrimaryGrade` on ACEScg, `LiftGammaGain` wheels and `ToneCurves` on ACEScct (the grading space),
`HueCurves(primaries: .rec2020)` on `ColorPipeline.linearRec2020`, and a `QualifiedGrade` on linear Rec.2020 (OKLCh)
or on the log codes (HSL). A `PrimaryGrade` runs in the encoding it was built for: one whose operation (or
enclosing qualified grade) runs in another encoding throws `incompatibleEncodings(.grade)`.

- **Weights.** Build wheels, tone-curve luma and zone masks with `ColorPipeline.luminanceWeights(for:)` of the
  operation's encoding; their BT.709 default is not rewritten. Wheels and tone curves need nonnegative weights, so
  a DaVinci Wide Gamut operation takes a nonnegative row such as linear Rec.2020's.
- **Encodings.** Hue curves and OKLCh qualifiers take zero-origin, relative linear BT.709 or BT.2020 RGB with D65,
  matching their `OKLabPrimaries` exactly; anything else throws `incompatibleEncodings(.grade)`.
- **Edits.** Grading values travel in `curves`: editing them keeps the kernel source, so `MetalTables.update(from:)`
  rebinds new values on the cached pipeline. Modes, curve presence and point counts, qualifier axes and space, and
  a qualified grade's inner stages are structure and compile a new kernel.
- **Identity.** Identity values return the input of each operation exactly, so an identity grade equals the same
  encoding route without stages bit for bit on the CPU.
