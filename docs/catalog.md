# Profile catalog

Persist a picker's selection using `CatalogEntry.id`. Show and search `commonName` in pickers. The generated ICC embeds the Prism `displayName`. A document assignment retains its complete ICC payload and origin. When opening a document with an embedded profile, construct `ICCProfile(bytes:)` from the file and use that profile throughout opening, display, conversion and saving. Catalog IDs and ICC descriptions cannot reconstruct a document assignment.

For decoded video, [CICP signal descriptions](video.md#cicp-and-video-signal-description) map tags to RGB
encodings. [ColorPipeline](rendering.md#colorpipeline) uses those encodings and the catalog's working
spaces to build a display or export plan.

## Resolve a selection

Construct `CatalogResolver()` off the main thread and reuse it for the picker. It indexes the ICC descriptions and SHA-256 digests of CMYK files discovered by `InstalledProfile.all`. Rebuild it after the user changes their profile installation.
To restrict discovery to ColorSync profile directories, initialize with
`CatalogResolver(files: InstalledProfile.all(.cmyk, discovery: .colorSyncOnly).map(\.url))`.

```swift
let resolver = CatalogResolver()
if let entry = ProfileCatalog.entry(id: savedID) {
    let choice = resolver.resolve(entry)
    let decision = profileCapability(choice, mode: .cmyk, depth: 16, operation: .convertTo)
    // Use the same decision in the picker, command handler and document engine.
    if case .allowed = decision, case .available(let icc, _) = choice.availability {
        let assignment = ProfileAssignment(profile: icc, origin: .assigned)
        // Retain assignment with the document.
    }
}
```

`ProfileResolution` carries the entry, its provenance and either an inspected, ColorSync-validated profile or a reason and a recovery action. An available file includes its URL. For `.locateFile`, let the user choose an ICC file and call `resolve(_:locatedAt:)`. For `.chooseFile`, present the candidate URLs. Byte-identical copies share a digest. Different files with the same ICC description require an explicit choice. The resolver checks the chosen file's current bytes, color model, description and any publisher fingerprint again.

| Provenance | Resolution |
| --- | --- |
| Generated | `ICCWriter` emits a normalized v4 profile from the entry's typed definition and Prism description. Typed video entries expose a definition and report that an interchange profile is unavailable. |
| System | Read Generic CMYK Profile, Generic Gray Profile or Generic Gray Gamma 2.2 Profile through ColorSync’s named-profile API. |
| Standards body | Match both the publisher's ICC description and the SHA-256 of its complete distributed file. The package contains no press profiles. |
| Installed only | Match an installed file's internal ICC description. A missing file yields a reason and a file-panel action. |

Five working entries request named ColorSync bytes first: sRGB IEC61966-2.1, Adobe RGB (1998), Display P3, Rec. ITU-R BT.709-5 and Rec. ITU-R BT.2020-1. The internal description and model must match the entry. On absence or mismatch, the resolver emits the publication-derived fallback. The entry's provenance describes its definition; the resolution's `byteSource` identifies the returned payload. Use `generatedProfile()` to request the owned version explicitly. Linear variants and image P3 always generate their own ICC.

The owned and system Adobe RGB, Display P3 and BT.709 represent the same nominal transfer and primaries, subject to ICC precision. The system sRGB samples the IEC curve, and system BT.2020 uses coefficients distinct from the 10-bit definition. Their `ownedRelationship` records the curve difference. A named relation never selects a conversion implementation. ProPhoto stays distinct from the system ROMM profile with a toe. Gray Gamma 2.2 uses a pure power while Generic Gray Gamma 2.2 uses an sRGB-shaped curve.

A printing condition groups separations. For example, Coated FOGRA39 (ISO 12647-2:2004) and ECI's ISO Coated v2 share FOGRA39. They have separate IDs and separate file identities. The ECI fingerprints identify the 2004 and 2009 Offset distributions. The GRACoL, SWOP, SNAP and Japan Color fingerprints identify the ICC Registry files. The registry lists IDEAlliance for GRACoL and SWOP, the SNAP Committee for SNAP 2007 and the Japan Printing Machinery Association for Japan Color 2011. [ECI archives](https://eci.org/doku.php_id=en_downloads.html) and [ICC Profile Registry](https://registry.color.org/profile-registry/).

## Definitions

`WorkingSpaces.swift` records xy primaries, white chromaticity, transfer, normalized range and a publication for each working space. Legacy photographic spaces use the published working-space table, including the pure 1.8 ProPhoto photographic form. ISO ROMM specifies a linear toe. The two definitions have different shadow values. The 1998 RGB profile uses the published exponent 563/256 and the compatible-profile wording. [Working-space table](http://www.brucelindbloom.com/WorkingSpaceInfo.html), [ISO ROMM definition](https://registry.color.org/rgb-registry/files/ROMMRGB.pdf), [Adobe RGB (1998) definition](https://registry.color.org/rgb-registry/adobergb).

The D50 working definitions use the ICC PCS tristimulus white (0.9642, 1, 0.8249). The ICC registry gives these values explicitly for ROMM characterization. For ColorMatch and Wide Gamut, the working-space definitions name illuminant D50 and Prism uses its ICC realization. The named gray powers and halftone models also adopt this PCS neutral axis. [ICC.1 §7.2.16](https://archive.color.org/specification/ICC.1-2022-05.pdf), [ROMM characterization](https://registry.color.org/rgb-registry/files/ROMMRGB.pdf).

Wide Gamut uses monochromatic primaries at 700, 525 and 450 nm. The CIE 1931 2° matching-function triples are (0.01135916, 0.004102, 0), (0.1096, 0.7932, 0.05725001) and (0.3362, 0.038, 1.77211). Dividing X and Y by X+Y+Z gives each primary's xy. [Published Wide Gamut setup](https://data.epo.org/publication-server/rest/v1.2/publication-dates/20000628/patents/EP1014687NWA2/document.pdf), [CIE 018:2019 Table 6](https://doi.org/10.25039/CIE.DS.xvudnb9b).

Image P3 uses P3-D65 and the sRGB transfer. Cinema entries combine the P3 primaries with the indicated white and exponent. The D60 cinema entry uses the CIE 15:2004 daylight locus at 6000 K. BT.709 and BT.2020 signal encodings use inverse camera transfer on decode. BT.2020 uses the published 10-bit coefficients. The explicit Gamma 2.4 entries describe a zero-black display. All use full-range RGB codes. [Display P3](https://registry.color.org/rgb-registry/displayp3), [Academy discussion of CIE D60 and the ACES working white](https://docs.acescentral.com/white-point/), [BT.709-5](https://www.itu.int/rec/R-REC-BT.709-5-200204-S/en), [BT.2020-1](https://www.itu.int/rec/R-REC-BT.2020-1-201406-S/en), [BT.1886](https://www.itu.int/rec/R-REC-BT.1886/en).

Named gray powers use a D50 neutral axis as a Prism modeling choice. Standard gray uses the D65 sRGB neutral axis. For halftones with midpoint gain `g`, `u` is the device code fraction increasing toward white. The Yule–Nielsen model with ideal paper and solid endpoints gives `Y = u^n` with `n = log(0.5 − g) / log(0.5)`. Below the code where the two cross, a linear shadow segment `Y = u / 16` replaces the power, so the darkest codes keep a finite slope; 16 is the slope limit ISO 22028-2 gives ROMM RGB. No value in the curve is fitted to another profile.

`VideoSpaces.swift` records signal primaries, reference, units and full signal range. PQ has an absolute 10,000 cd/m² peak. Unsuffixed Prism PQ uses 100 cd/m² working white. A PQ W suffix specifies cd/m². Display HLG carries a zero-black, 1,000 cd/m², system-gamma 1.2 display model and W in cd/m². Apply the inverse HLG OETF to each channel, then call `displayLight(fromScene:)` on the triplet. Scene HLG's W is a percentage of encoded signal, which the inverse OETF maps to relative scene light. V-Log uses Panasonic's transfer on Rec.709 primaries and a relative scene scale. [BT.2100](https://www.itu.int/rec/R-REC-BT.2100/en), [BT.2408](https://www.itu.int/pub/R-REP-BT.2408), [Panasonic V-Log](https://content.connect.panasonic.com/jp-ja/fai/file/73781).

## Scene-referred spaces

`SceneWorkingSpaces.swift` and `CameraSpaces.swift` define typed scene-referred RGB spaces as `VideoDefinition`s with `reference: .scene`, relative scene light with diffuse white at 1.0 (`VideoWhite.relativeScene(1)`), full-range signal codes and no display model. A linear space uses `.gamma(1)`; a log space uses `TransferFunction.log(_:)` with the owner's curve, or `.vLog` for Panasonic. They have no ICC interchange profile and no linear variant. IDs start with `scene.` for working spaces and `camera.` for camera encodings; `CatalogEntry.representation` reports `.scene(.linear)` or `.scene(.log)` for exactly these prefixes. Display names are `Prism` followed by the common name.

| ID | Primaries and white | Transfer | Source |
| --- | --- | --- | --- |
| `scene.aces2065-1` | AP0, ACES white | Linear | Academy ACES2065-1 specification, primaries and white point tables; SMPTE ST 2065-1:2021 |
| `scene.acescg` | AP1, ACES white | Linear | Academy ACEScg specification, AP1 primaries table |
| `scene.acescct` | AP1, ACES white | `.acesCCT` | Academy ACEScct specification (S-2016-001) |
| `scene.davinci-wg`, `scene.davinci-wg-intermediate` | DaVinci Wide Gamut, D65 | Linear; `.davinciIntermediate` | DaVinci Resolve 17 Wide Gamut Intermediate v1.1, p. 3 |
| `scene.awg3` | ARRI Wide Gamut 3, D65 | Linear | ALEXA Log C Curve – Usage in VFX (09-Mar-17), Appendix, ALEXA Wide Gamut RGB |
| `scene.awg4` | ARRI Wide Gamut 4, D65 | Linear | ARRI LogC4 Specification (23 January 2025) §4.2 |
| `scene.rec709-linear`, `scene.p3-d65-linear`, `scene.rec2020-linear` | BT.709, P3 with D65, BT.2020 | Linear | The catalog's ITU and SMPTE primaries |
| `camera.slog3-sgamut3`, `camera.slog3-sgamut3cine` | S-Gamut3, S-Gamut3.Cine, D65 | `.sLog3` | Sony Technical Summary for S-Gamut3.Cine/S-Log3 and S-Gamut3/S-Log3 V1.00, p. 7 |
| `camera.logc3-ei800-awg3` | ARRI Wide Gamut 3, D65 | `.logC3` at EI 800 | ALEXA Log C Curve – Usage in VFX, Appendix |
| `camera.logc4-awg4` | ARRI Wide Gamut 4, D65 | `.logC4` | ARRI LogC4 Specification §4.1–4.2 |
| `camera.log3g10-rwg` | REDWideGamutRGB, D65 | `.log3G10` | RED 915-0187 Rev C, p. 1 |
| `camera.vlog-vgamut` | V-Gamut, D65 | `.vLog` | Panasonic V-Log/V-Gamut Reference Manual Rev.1.0 §4.1 |
| `camera.bmdfilm5-bmdwg5` | Blackmagic Wide Gamut, its own white (0.3127170, 0.3290312) | `.blackmagicFilmGen5` | Blackmagic Generation 5 Color Science Technical Reference (May 2021), p. 1 |
| `camera.flog-fgamut`, `camera.flog2-fgamut` | F-Gamut (BT.2020 primaries), D65 | `.fLog`, `.fLog2` | Fujifilm F-Log Data Sheet Ver.1.2 §3, F-Log2 Data Sheet Ver.1.1 §3 |
| `camera.nlog-bt2020` | BT.2020, D65 | `.nLog` | Nikon N-Log Specification Document 1.0.0 §3 |
| `camera.dlog-dgamut` | D-Gamut, D65 | `.dLog` | DJI D-Log and D-Gamut white paper, Zenmuse X9, Rev.1.0, p. 7 |

`video.709-vlog` uses Rec.709 primaries. `camera.vlog-vgamut` uses V-Gamut. ARRI tabulates LogC3
per exposure index. `ProfileCatalog.logC3(exposureIndex:)` returns the entry for any
`LogC3ExposureIndex`, with ID `camera.logc3-ei<index>-awg3`, and `ProfileCatalog.entry(id:)`
resolves those IDs. `entries` lists EI 800. A resolved scene entry reports the entry's
`.scene` representation so the picker, dispatch and engine share one decision. Canon Log 2 and 3
curves are available independently of Cinema Gamut. The catalog omits Cinema Gamut because Canon's
public documents omit its primaries. Apple Log is available as [codec metadata](video.md#codec-qualification).

ACES and ARRI spaces request CAT02. The other catalog scene spaces request Bradford. Between different
whites, CAT02 takes precedence over Bradford, and CAT16 takes precedence over CAT02 if a caller chooses
it for the other endpoint. Academy P-2013-001 §4.7.4.1 allows Bradford or CAT02 for adapting to the ACES
white, and ARRI's AWG4 → AP0 matrix (LogC4 Specification Eq. 6a) is CAT02 from D65. The engine's CAT02
result differs from RED's and Panasonic's published AP0 matrices by up to 0.006.
See [Chromatic adaptation](video.md#chromatic-adaptation).

`SceneCatalogTests` freezes each space's RGB → XYZ matrix and one conversion each way with ACES2065-1. It checks the derived matrices against those the owners publish, within half a unit of the last published decimal: DaVinci, ARRI (AWG3, AWG4 and AWG4 → AP0), Panasonic, Blackmagic and the Academy's AP0 ↔ AP1 matrices. RED's matrices agree within one unit of their sixth decimal. DJI's four-decimal matrices differ from its two-decimal primaries by up to 1.8e-4. Sony, Fujifilm and Nikon publish primaries only.

## Capabilities

Call the Core function `profileCapability(_:mode:depth:operation:)` or `profileCapability(_:mode:format:operation:)` with the resolution used for the command. A document depth of 8 or 16 means integer samples and 32 means float, as `SampleFormat(documentDepth:)` maps them, so both forms give the same decision for those depths. `SampleFormat` also names 10- and 12-bit integers and 16-bit float. An unresolved external catalog entry asks the caller to resolve it. For `.openPreserving`, pass the actual embedded ICC profile to check its channel model and availability as a document profile. The caller validates the incoming sample layout and depth. Use the working-space operations for creation, new assignments, conversion destinations, display and export.

| Working representation | Allowed depths |
| --- | --- |
| SDR RGB, gray, CMYK | 8 and 16 |
| Linear RGB matrix or linear gray neutral axis | 8, 16 and 32 |
| Qualified PQ, HLG or log RGB | 16 |
| Verified typed PQ, HLG or log RGB (`video.*`) | 16- and 32-bit float for `.assign`, `.convertTo`, `.export` |
| Unqualified HDR or log | None |

Half float (`.float16`) is allowed wherever 32-bit float is. ICC working spaces deny 10- and 12-bit
integers for operations other than `.openPreserving`. Preserving open checks the color model and
availability before allowing the caller's format. The typed-video row describes encoding eligibility.
An ICC assignment still requires ICC bytes.

Scene-referred spaces (`.scene`) are RGB only. A preserving open accepts every format. A scene space has no ICC profile to embed, so it is never a document's profile, and scene light reaches a display only through a view transform.

| Scene signal | `.createDocument`, `.display` | `.convertTo` | `.assign`, `.export` |
| --- | --- | --- | --- |
| Linear | None | 16- and 32-bit float | 16- and 32-bit float |
| Log | None | 16- and 32-bit float | 10-, 12- and 16-bit integer, 16- and 32-bit float |

Use `linearVariant()` to obtain a generated photographic space's explicit linear-light entry, and
persist its ID. A dot-gain entry has no linear variant. For float working operations on a supplied ICC,
Core requires a clean inspection, an XYZ PCS and white point, three colorants for RGB or the gray
neutral axis, identity TRCs and no overriding transform tag. CICP transfer values 9, 10, 16 and 18
restrict HDR and log ICC qualification. `untaggedVideoDigests` restricts known untagged video ICCs by
exact payload identity. ICC has no universal signal classification for anonymous LUTs. A caller with
authoritative container signal metadata can supply a `ProfileCapabilitySource` that carries the
classification and retain the exact ICC assignment for transforms. The catalog's typed video
encodings (`video.*`) are unqualified for integer samples. Their
`verifiedVideoSignal` (`.pq`, `.hlg`, `.log`) qualifies them for 16- and 32-bit float assignment, conversion and
export. Document creation and display stay denied: they have no ICC profile and reach a display through a view
transform or display mapping. A `ProfileResolution` reports its entry's signal; an ICC profile, CICP-tagged or
not, never has one.

## HDR and log definitions

PQ uses absolute display light. Scene HLG uses the stated signal percentage as scene white.
Display HLG applies the catalog OOTF and uses the stated luminance as graphics white. `HLGDisplay.systemGamma(peak:)` gives the BT.2100 nominal system gamma for another display peak. V-Log uses
unit scene reflectance. Catalog creation requires a qualified interchange profile.

## Add and verify an entry

1. Choose a permanent ID independent of both names. Add its definition to `WorkingSpaces.swift`, `VideoSpaces.swift`, `SceneWorkingSpaces.swift`, `CameraSpaces.swift` or `PressSpaces.swift`. Record a publication and modeling choices for generated entries. For a press separation use the publisher's exact ICC description, its condition and, for a standards-body entry, the SHA-256 of the published file.
2. Verify both resolution and eligibility. A new generated ICC and each supported linear variant need whole-payload fixtures in `GeneratedDigests.swift`. A numerical or byte change to a released profile requires the engine's behavior-version compatibility process.
3. Run `swift test --filter PrismColorCatalogTests`. The mandatory checks exercise public definitions, file-panel matching, owned video metadata, system resolution and document capabilities. Specimen tests compare a generated profile with the macOS system profile of the same space, found by digest. When macOS ships one, add its digest and comparison case, and record discrepancies as per-metric bounds with their measured causes. Keep profile payloads outside git.
4. Run `swift build`, `swift test` and `swift test -c release` from the package root.

The specimen comparison checks maximum absolute PCS colorant error and error in native-white XYZ
reconstructed by inverse chromatic adaptation. This places v2 device whites and v4 adapted whites
on the same basis. The default caps allow two signed-15.16 steps on colorants and four on reconstructed
white for coefficient rounding and matrix inversion. Check all channels at 4,097 codes including both
endpoints. The normalized curve cap is two 16-bit steps for parametric or sampled curves. For a legacy
u8.8 exponent the cap is 0.0005, allowing a half exponent step propagated through the power near gamma 1.8.
Compute maximum CIEDE2000 through linked relative-colorimetric ColorSync transforms to Generic XYZ with
black point compensation off, on a 9³ RGB cube or all 256 gray codes. The default 0.03 ΔE00 envelope allows
fixed-point rounding amplified by the Lab transform near dark neutrals. `SpecimenDigests.swift` lists
specimen-specific bounds. The raw tag and ramp checks enforce their own budgets.

`CatalogEncodingTests` independently gates emitted colorants and TRCs against the owned definition and prints the linked CMM's XYZ residual. ColorSync can apply different shadow or video rendering from evaluation of the tag equation.

## Recognizing embedded profiles

Use `resolver.entry(matching: embedded)` for picker metadata. The internal description narrows the search to candidate generated, linear, system or resolved external payloads. The comparison checks every byte including trailing data, except the ICC header flags (44–47), rendering intent (64–67) and profile ID (84–99). A standards-body exact digest also works without an installation. Header-variant recognition needs a canonical payload to compare. Continue to store and transform the original embedded bytes under their exact SHA-256. [ICC.1 §7.2.18](https://archive.color.org/specification/ICC.1-2022-05.pdf).
