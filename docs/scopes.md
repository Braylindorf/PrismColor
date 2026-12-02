# Video scopes

Choose the input signal or scene-linear light for the scope before dispatch. For source decoding, see
[Video](video.md#video-sources). For display and export encodings, see [ColorPipeline](rendering.md#colorpipeline).

`VideoScopes.swift` in `PrismColorCore` defines the `Double` reference. The GPU kernels use the same
mappings in `Float`. Select `behavior:` (default `.v1`) when creating a scope configuration or passing
a sample to a standalone mapping.

## Rasters

A scope raster is 1…4,096 bins per side with its origin at the top left. A normalized coordinate
`t` lands in bin `min(floor(t × n), n − 1)`, so both ends are inclusive. Coordinates outside [0, 1]
and non-finite values contribute no bin.

## Waveform

`VideoScopes.Waveform` takes straight, range-decoded R′G′B′ or Y′CbCr and plots luma, an RGB parade or a Y′CbCr parade.
Y′ = K·R′G′B′, Cb = (B′ − Y′)/(2(1 − Kb)), Cr = (R′ − Y′)/(2(1 − Kr)) with the selected `YCbCr` matrix's weights.
The IRE scale is 100 × the plotted component: digital black is 0 IRE and nominal white 100 IRE, so narrow-range
luma code `c` sits at 100 × (c − 16f)/(219f), f = 2^(bits − 8), and footroom and headroom stay below 0 and above
100. Chroma plots as signed percent around neutral. The PQ scale clamps each R′G′B′ channel to [0, 1], decodes it
with the PQ EOTF and plots cd/m² (luma is the decoded channels' dot product with K). A column bins at its source
pixel center in its lane. A value bins at `(hi − value)/(hi − lo)` rows down,
with default limits −10…110 IRE for luma and RGB, −60…110 for Y′CbCr, and 0…10,000 cd/m² for PQ.
The raster width must divide evenly into its lanes, and the limits must have a finite, positive span.
Use PQ only for luma or an RGB parade.
[BT.709-6 items 3.2–3.4](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.709-6-201506-I%21%21PDF-E.pdf),
[BT.2020-2 Tables 4–5](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2020-2-201510-I%21%21PDF-E.pdf),
[BT.2100-3 Table 4](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2100-3-202502-I%21%21PDF-E.pdf)

## Vectorscope

Cb plots right and Cr up at `(0.5 + gain × Cb, 0.5 − gain × Cr)`, with gain 1 by default. The 75% and
100% bar targets apply the selected `YCbCr` matrix to the bar component patterns of
[BT.2111-3 Annex 1 Table 2](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2111-3-202505-I%21%21PDF-E.pdf)
(white, yellow, cyan, green, magenta, red, blue, black as 111, 110, 011, 010, 101, 100, 001, 000, scaled by 0.75
or 1). Targets mark the six chromatic bars, and each box spans ±0.015 chroma around its center.
PrismColor's skin-tone guide is the ray from neutral bisecting the 100% red and yellow chroma directions.

## Chromaticity charts

Linear RGB in a supplied encoding, divided by its largest magnitude, goes to XYZ with the
encoding's native white (its `toD50` matrix with the Bradford adaptation to D50 removed), then to CIE 1931 xy or
CIE 1976 u′v′ = (4X, 9Y)/(X + 15Y + 3Z). Black and non-positive denominators give no point. `gamutTriangle()`
projects the supplied encoding's primaries and white, including Rec.709, P3-D65 and Rec.2020.
Charts plot unit axes increasing
right and up. [CIE 1976 UCS](https://cie.co.at/eilv/162)

## False color

PrismColor's bands use relative scene-linear luminance `s` with gray g = 0.18 and clip points at 0 and 1.
Interior cuts sit −4, −2, −0.5, +0.5 and +2 stops from gray and belong to the brighter band.
Colors are encoded sRGB.

| Band | Interval | sRGB |
| --- | --- | --- |
| Black clip | `s ≤ 0` | (0.4, 0, 0.65) |
| Deep shadow | `0 < s < g/16` | (0, 0.25, 0.75) |
| Shadow | `[g/16, g/4)` | (0, 0.65, 0.85) |
| Low midtone | `[g/4, g/√2)` | (0.25, 0.3, 0.4) |
| Middle gray | `[g/√2, g·√2)` | (0.15, 0.75, 0.35) |
| Upper midtone | `[g·√2, 4g)` | (0.75, 0.7, 0.55) |
| Highlight | `[4g, 1)` | (1, 0.65, 0) |
| White clip | `s ≥ 1` | (1, 0.2, 0.15) |

`VideoScopesTests` freezes exact bins for both bar amplitudes and both matrices on the vectorscope, the luma
waveform and both parades, narrow-range black, white and container endpoints at 8, 10 and 12 bits, PQ at 100,
203, 1,000 and 10,000 cd/m², D65 and the gamut vertices in both charts, and the false-color boundaries.

## GPU scope kernels

`VideoScopeKernels` (`PrismColorMetal/VideoScopeKernels.swift`) loads one fixed Metal library per device with
`VideoUniforms.compileOptions()`. The waveform, vectorscope and chromaticity configurations hold their settings in
uniforms, so changing a scope never compiles. Scopes read full-resolution 2D `rgba16Float` or `rgba32Float`
textures. Histograms read straight color from the first three lanes and ignore alpha. Textures must use
the scope device, allow shader access and contain at most `UInt32.max` pixels.

Create a configuration with `Histogram.waveform`, `.vectorscope` or `.chromaticity`.
`makeHistogramBuffer(for:frame:)` validates the frame before allocating counts. Encode `clear(_:for:to:)` on a
blit encoder, then `dispatch(_:frame:counts:to:)` on a compute encoder: the frame binds at texture 0, the counts
at buffer 0 and the 112-byte uniforms at buffer 1. Counts are tightly packed `UInt32` values at
`y · raster.width + x`, origin top left. Clear before each independent frame and use shared storage for CPU
readback after completion. The default is private storage. When accumulating across frames, keep each
bin within `UInt32.max`. Counts are exact
integer atomics, so they do not depend on scheduling.

Waveforms process up to eight consecutive source rows per thread. Each thread computes its output column once,
reuses the row mapping for bit-identical samples and accumulates runs of equal bins. A threadgroup table indexed
by the low row and column bits merges those runs after checking the full bin index; collisions go directly to the
output with atomics. Each parade bins all three lanes in one dispatch. The vectorscope and chromaticity charts
combine repeated bins across up to four rows per thread and issue one atomic add when a SIMD group agrees on a
bin.

`dispatchFalseColor` takes relative luminance in lane 0, or linear RGB in lanes 0–2 with supplied luminance
weights. Texture 0 is the input and texture 1 a same-size output in disjoint storage. The palette and
luminance uniforms are buffers 0 and 1. The kernel writes opaque encoded sRGB band colors for finite
luminance and transparent black otherwise.

`VideoScopeKernelsTests` checks that 75% and 100% BT.709 and BT.2020 bars give exactly the `Double` reference's
histograms. On dense random frames a `Float` bin differs from the `Double` one for a few samples in 269,357 on the
IRE scales and the charts, and up to about 0.4% on the PQ scales, whose decode is steep near black.
Each affected sample stays within one bin and on the same side of the viewport edge. `frozenScopeCounts` freezes
SHA-256 digests of every histogram mode's GPU counts on a dense 509×523 frame with signed values, NaN, both
infinities and bin-edge samples. In release builds the test times each scope separately on a 3840×2160
`rgba16Float` frame with command-buffer GPU timestamps, 8 warm-up and 32 measured runs. On a MacBookPro18,3
(Apple M1 Pro), mean (p95) times are 1.03 (1.12) ms for IRE luma, 1.00 (1.02) ms for PQ luma, 1.37 (1.37) ms for
the RGB IRE parade, 1.21 (1.23) ms for the Y′CbCr IRE parade, 1.44 (1.45) ms for the RGB PQ parade, 0.62 (0.63) ms
for the vectorscope, 1.07 (1.07) ms for CIE xy, 1.03 (1.03) ms for CIE u′v′ and 0.77 (0.77) ms for false color.
