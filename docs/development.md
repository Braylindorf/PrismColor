# Developing PrismColor

A Swift 6 package (tools 6.2) for macOS 26 and later. It uses Apple frameworks only, with no third-party packages.

Color accuracy is the product. A change that alters an output number is a behavior change, never a refactor.

The engine owns per-pixel color math, including grading stages, mattes from qualifiers and keyers, and HDR10+
metadata. Operations that read neighboring pixels (blur, erode, dilate, denoise) belong to the app, as do UI, node
graphs and keyframe storage. Dolby Vision is out of scope because the format is licensed.

## Build and test

```sh
swift build
swift test                               # everything
swift test --filter PrismColorCoreTests  # one target
```

The suite must pass on a Mac with nothing installed but macOS and Xcode. A test that needs a system profile finds it
by digest and skips with a clear message when macOS ships different bytes. Time conversions in release builds only.

## Find the code

```
PrismColorCatalog → PrismColorApple → PrismColorCore
PrismColorCatalog → PrismColorCore ← PrismColorMetal
PrismColorVideo   → PrismColorCore, PrismColorMetal
```

| Module | Holds |
| --- | --- |
| `PrismColorCore` | Pure Swift ICC inspection, identity, writing, CPU evaluation, ISO black point estimation and capability policy. Typed encodings, transfer functions, colorimetry, video signal math and CPU source fetch. Display rendering, `ColorPipeline` and display gamut mapping, float LUTs, `.cube`, CDL, CLF reading and writing, LUT baking, grading stages (primary corrections, wheels, tone and hue curves, qualifiers), keying and spill suppression, broadcast-legal checks, HDR light-level analysis, HDR10+ metadata and reference scope math. |
| `PrismColorApple` | ColorSync and CoreGraphics profile validation, transforms, black point handling, caching, batch conversion, system and installed profiles, and the ICC → scene-linear `SceneBridge`. |
| `PrismColorCatalog` | Stable picker entries, publication-derived RGB and gray profiles, typed video and scene encodings, exact-file resolution and provenance. |
| `PrismColorMetal` | Transform plan emission, lookup-table resources, source fetch and fused and uber video kernels with matte output, per-frame table updates, the per-device pipeline cache, GPU light-level analysis and GPU scope kernels. Shader sources are Swift strings. |
| `PrismColorVideo` | CoreVideo, CoreMedia, AVFoundation, VideoToolbox, QuartzCore and AppKit integrations for color tags, HDR metadata, the pixel-buffer-to-Metal texture bridge, HDR10+ SEI and sample attachments, Rec.709 viewing and export policy, and EDR display. |

| Guide | Covers |
| --- | --- |
| [Architecture](architecture.md) | ICC conversions, Lab, black point, Metal plans |
| [Catalog](catalog.md) | Choosing and resolving profiles, where each definition comes from |
| [Video](video.md) | Encodings, signal math, source fetch, GPU kernels, the scene bridge, viewer policies |
| [Rendering](rendering.md) | ACES 2.0, tone mapping, Prism Filmic, `ColorPipeline` |
| [Looks and grading](looks.md) | LUTs, CDL, CLF, grading stages, qualifiers, keying |
| [Scopes](scopes.md) | Waveform, vectorscope, histogram on the CPU and GPU |
| [Testing](testing.md) | What checks the numbers, recorded tables, benchmarks |

Tests mirror the modules (`Tests/PrismColor*Tests`), and `PrismColorRegressionTests` freezes released ICC output.

## Rules that are easy to break

1. **Keep every number traceable.** The repository holds our code, our generated profiles, published constants and
   numbers recorded from this engine. A third party's profile, image or software output is never bundled, committed, resampled or
   fitted. Tests read generated profiles and macOS system profiles, and nothing else installed on the machine.
   The Academy's published ACES renders are an optional check from the ignored `Local/` folder. Cite the published
   definition behind the math, and credit code derived from an open-source project in its file header and in
   [NOTICE](../NOTICE).
2. **Build a profile from its published definition.** A generated profile comes from a standard, licensed
   characterization data or our own measurement, and its catalog entry records which. Give it our own
   description; follow the trademark owner's naming guidance where a name is a trademark.
3. **A profile is its exact bytes.** Identity is the SHA-256 of the complete payload. Never rebuild,
   normalize or re-serialize a profile that came from a file or the system. Names, ICC profile IDs and
   catalog identifiers are metadata.
4. **Numbers are a contract.** ICC profile conversions and video operations preserve their numerical
   results for a given set of inputs and options. A deliberate change adds a selectable behavior
   version and fixtures for both versions. Existing behavior stays selectable. Use [VideoMath](video.md#behavior-version)
   for opt-in changes. Keep released enum cases and function signatures source-compatible.
   Check a minor release with `swift package diagnose-api-breaking-changes <previous-tag>` and the client tests. Generated profile bytes are frozen by digest tests.
5. **Default to black point mode `.off`**, with both ColorSync flags false. `.colorSyncOption` enables both
   flags for ColorSync compatibility. `.neutralXYZScale` maps black in XYZ with both flags off.
6. **One owner per adjustment.** When a conversion mixes our analytic math with an ICC leg, exactly one side
   applies media-white scaling, the perceptual black adjustment and black point compensation. A mixed path
   is enabled per rendering intent only after it passes its comparison with the linked ColorSync transform.
7. **Validate before allocating.** Profile sizes, tag offsets, curve counts and table dimensions from a file
   are checked against bounds before memory or GPU resources are created. No force-unwraps on file input.
8. **Say what the samples are.** Every conversion takes straight (unassociated) samples with a declared
   channel layout, range and precision. Alpha travels beside color and is never converted. Associated
   (premultiplied) samples enter only through an explicit `AlphaPolicy` on the video runtime
   ([Video](video.md#alpha)); the ICC display kernel's coverage input is its own documented case.
9. **The same decision everywhere.** What a profile can do at a given depth and operation comes from one
   capability function, which apps use for their menus, their dispatch and their engines alike.
10. **A Swift build does not compile the shaders.** After any shader change run the Metal tests.

## Releases

Versions follow [Semantic Versioning](https://semver.org). A released tag never moves, and released numbers don't
change: new math ships as a behavior version that callers opt into.

A change that alters a contract updates the guide that owns it in the same change. The guides describe how the code
works now; history stays in git.
