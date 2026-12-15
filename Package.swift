// swift-tools-version: 6.2
import PackageDescription

// PrismColor — the color engine inside Chroma, the image editor for macOS.
// Module graph (arrows = "depends on"):
//   PrismColorCatalog → PrismColorApple → PrismColorCore
//   PrismColorCatalog → PrismColorCore ← PrismColorMetal
//   PrismColorVideo → PrismColorCore, PrismColorMetal
// Only Apple frameworks are used. No third-party packages.

let package = Package(
    name: "PrismColor",
    platforms: [.macOS(.v26)],
    products: [
        .library(name: "PrismColorCore", targets: ["PrismColorCore"]),
        .library(name: "PrismColorApple", targets: ["PrismColorApple"]),
        .library(name: "PrismColorCatalog", targets: ["PrismColorCatalog"]),
        .library(name: "PrismColorMetal", targets: ["PrismColorMetal"]),
        .library(name: "PrismColorVideo", targets: ["PrismColorVideo"]),
    ],
    targets: [
        // Pure Swift: ICC bytes and identity, encodings, transfer functions, colorimetry, reference math, options.
        .target(name: "PrismColorCore"),
        // ColorSync and CoreGraphics: profile validation, transform construction, caching, batch conversion.
        .target(name: "PrismColorApple", dependencies: ["PrismColorCore"]),
        // Named entries, generated profiles, discovery of installed profiles, provenance records.
        .target(name: "PrismColorCatalog", dependencies: ["PrismColorCore", "PrismColorApple"]),
        // Transform plans compiled to Metal stages and lookup-table resources. Shader sources are Swift strings.
        .target(name: "PrismColorMetal", dependencies: ["PrismColorCore"]),
        // CoreVideo, CoreMedia, AVFoundation, VideoToolbox, QuartzCore and AppKit: video metadata, EDR, pixel buffers.
        .target(name: "PrismColorVideo", dependencies: ["PrismColorCore", "PrismColorMetal"]),
        // Synthetic ICC profiles shared by the tests.
        .target(name: "ICCFixtures", dependencies: ["PrismColorCore"], path: "Tests/ICCFixtures"),
        .testTarget(name: "PrismColorCoreTests", dependencies: ["PrismColorCore", "ICCFixtures"]),
        .testTarget(name: "PrismColorAppleTests", dependencies: ["PrismColorCore", "PrismColorApple", "ICCFixtures"]),
        .testTarget(name: "PrismColorCatalogTests", dependencies: ["PrismColorCore", "PrismColorApple", "PrismColorCatalog"]),
        .testTarget(name: "PrismColorMetalTests", dependencies: ["PrismColorCore", "PrismColorApple", "PrismColorMetal", "ICCFixtures"]),
        .testTarget(name: "PrismColorVideoTests", dependencies: ["PrismColorCore", "PrismColorMetal", "PrismColorVideo"]),
        // Freezes the integer output of ICC conversions and checks the batch path against the Double reference.
        .testTarget(name: "PrismColorRegressionTests",
                    dependencies: ["PrismColorCore", "PrismColorApple", "PrismColorCatalog", "ICCFixtures"],
                    resources: [.copy("conversions.tsv")]),
    ]
)
