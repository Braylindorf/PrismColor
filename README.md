<h1 align="center">PrismColor</h1>

<p align="center">
  <strong>Accurate color for Mac apps, from the press to HDR.</strong><br>
  The Swift and Metal color engine inside <a href="https://github.com/Braylindorf/Chroma">Chroma</a>, the image editor for macOS.
</p>

<p align="center">
  <a href="https://github.com/Braylindorf/PrismColor/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Braylindorf/PrismColor/actions/workflows/ci.yml/badge.svg"></a>
</p>

<table align="center">
  <tr>
    <td width="33%"><img src="docs/images/screen.webp" alt="A glass hummingbird in bright cyan, magenta and yellow"></td>
    <td width="33%"><img src="docs/images/soft-proof.webp" alt="The same hummingbird with softer cyan and magenta, as it would print"></td>
    <td width="33%"><img src="docs/images/ink-plates.webp" alt="Four small hummingbirds, one for each of the cyan, magenta, yellow and black inks"></td>
  </tr>
  <tr>
    <td align="center"><strong>On screen</strong></td>
    <td align="center"><strong>On press</strong></td>
    <td align="center"><strong>Ink by ink</strong></td>
  </tr>
</table>

<p align="center"><sub>PrismColor made the proof and the ink plates from the picture on the left.</sub></p>

## What it does

<table>
  <tr>
    <td width="25%"><strong>Print</strong></td>
    <td>Converts between RGB, CMYK, grayscale and Lab with ICC profiles, and previews how a picture will print.</td>
  </tr>
  <tr>
    <td width="25%"><strong>Video and HDR</strong></td>
    <td>Decodes log footage from ARRI, Sony, Canon, RED, Panasonic, Blackmagic, Fujifilm, Nikon and DJI cameras, and renders it for SDR or HDR screens, with ACES 2.0 built in.</td>
  </tr>
  <tr>
    <td width="25%"><strong>Grading</strong></td>
    <td>Color wheels, curves, keying and qualifiers, plus <code>.cube</code>, CDL and CLF looks.</td>
  </tr>
  <tr>
    <td width="25%"><strong>Scopes</strong></td>
    <td>Waveform, vectorscope, histogram and light levels.</td>
  </tr>
  <tr>
    <td width="25%"><strong>Speed</strong></td>
    <td>Turns a conversion into a Metal shader, so the GPU shows the color the CPU would compute.</td>
  </tr>
</table>

**Your colors stay put.** Updating PrismColor doesn't change the numbers your app already ships. Better math arrives as
a separate version that you switch to when you're ready.

## Add it to your app

You need macOS 26 and Swift 6.2. PrismColor uses Apple's frameworks and nothing else.

In Xcode, choose **File › Add Package Dependencies** and paste `https://github.com/Braylindorf/PrismColor`. In a
package, add:

```swift
.package(url: "https://github.com/Braylindorf/PrismColor", from: "1.0.0")
```

### Turn inks into screen color

```swift
import CoreGraphics
import PrismColorApple
import PrismColorCore

let press = try AppleProfile.named(CGColorSpace.genericCMYK)
let screen = try AppleProfile.named(CGColorSpace.displayP3)

let options = ConversionOptions(
    intent: .relativeColorimetric, blackPoint: .iso18619, policy: .prismV1)
let conversion = try ColorConversion.make(from: press, to: screen, options: options)

// Full magenta and yellow make a red.
let red = try conversion.convert16([0, 65535, 65535, 0])
```

### Turn camera footage into a shader

```swift
import PrismColorCatalog
import PrismColorCore
import PrismColorMetal

// Sony S-Log3 footage, rendered with ACES 2.0 for a Rec.709 display.
let entry = ProfileCatalog.entry(id: "camera.slog3-sgamut3cine")
if case .generated(_, .video(let camera))? = entry?.provenance {
    let pipeline = try ColorPipeline.aces(
        source: .scene(camera.signal), display: .rec709BT1886)
    let shader = try MetalProgram(pipeline.plan).source
}
```

## Pick the parts you need

| Library | What's in it |
| --- | --- |
| `PrismColorCore` | The color math, in pure Swift |
| `PrismColorApple` | Profiles from macOS and from files, and fast image conversion |
| `PrismColorCatalog` | Ready-made color spaces for a menu: working, press, video and camera |
| `PrismColorMetal` | Shaders for conversions, video and scopes |
| `PrismColorVideo` | AVFoundation, CoreVideo and HDR display support |

## Learn more

- [Architecture](docs/architecture.md): how conversions work
- [Catalog](docs/catalog.md): the built-in color spaces and where each one comes from
- [Video](docs/video.md), [Rendering](docs/rendering.md), [Looks and grading](docs/looks.md) and [Scopes](docs/scopes.md)
- [Testing](docs/testing.md): how the numbers are checked
- [Development](docs/development.md): building and changing PrismColor

## Contributing

Found a wrong color or another bug? [Open an
issue](https://github.com/Braylindorf/PrismColor/issues/new?template=bug_report.yml). For a security problem, follow the
[security policy](SECURITY.md) instead.

PrismColor is a solo project and doesn't accept pull requests, but you're free to fork it under the [Apache License
2.0](LICENSE). Forks must keep the copyright notice and the [NOTICE](NOTICE) file, state what they changed, and not use
the PrismColor name or logo to suggest endorsement.

## License and credits

Created by **Braylin**.

PrismColor is free to use, including in commercial apps, under the [Apache License 2.0](LICENSE). If you share it or an
app that includes it, keep the [NOTICE](NOTICE) file's credits.

The ACES 2.0 rendering is derived from the Academy's open-source [ACES
transforms](https://github.com/aces-aswf/aces-core), copyright Contributors to the ACES Project. OKLab is by [Björn
Ottosson](https://bottosson.github.io/posts/oklab/). Everything else is written from published standards, papers and
camera specifications, which the [guides](docs) cite. Product names belong to their owners and appear only to say which
formats PrismColor reads.
