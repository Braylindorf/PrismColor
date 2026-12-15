import Foundation
import simd

/// The element representation stored in one video plane buffer.
public enum VideoPlaneElementType: Hashable, Sendable {
    /// 8-bit unsigned normalized integers (read = code / 255).
    case uInt8
    /// 16-bit unsigned normalized integers (read = code / 65535), including 10- and 12-bit MSB-packed words.
    case uInt16
    /// IEEE 754 binary16 half-precision floats (read = value).
    case float16
    /// IEEE 754 binary32 single-precision floats (read = value).
    case float32
    /// 32-bit little-endian packed ARGB2101010 words (`kCVPixelFormatType_ARGB2101010LEPacked`):
    /// bits 30–31 alpha (code / 3), bits 20–29 red (code / 1023), bits 10–19 green (code / 1023),
    /// bits 0–9 blue (code / 1023).
    case argb2101010LEPacked
}

/// Raw element storage for one video plane, mirroring what a Metal texture read returns.
public enum VideoPlaneStorage: Hashable, Sendable {
    /// 8-bit unsigned normalized samples; `components` elements per texel.
    case uInt8([UInt8])
    /// 16-bit unsigned normalized samples; `components` elements per texel.
    /// 10- and 12-bit MSB-packed formats store left-justified 16-bit words here; packing correction is applied
    /// later by `VideoSourceDescriptor.signalStages(behavior:)`, not during the fetch.
    case uInt16([UInt16])
    /// IEEE 754 binary16 half-precision floats; `components` elements per texel.
    case float16([Float16])
    /// IEEE 754 binary32 single-precision floats; `components` elements per texel.
    case float32([Float])
    /// 32-bit little-endian packed ARGB2101010 words (`kCVPixelFormatType_ARGB2101010LEPacked`),
    /// one `UInt32` element per texel: A in bits 30–31, R in bits 20–29, G in bits 10–19, B in bits 0–9.
    case argb2101010LEPacked([UInt32])

    public var elementType: VideoPlaneElementType {
        switch self {
        case .uInt8: .uInt8
        case .uInt16: .uInt16
        case .float16: .float16
        case .float32: .float32
        case .argb2101010LEPacked: .argb2101010LEPacked
        }
    }

    /// Number of stored elements in the backing array.
    public var count: Int {
        switch self {
        case .uInt8(let values): values.count
        case .uInt16(let values): values.count
        case .float16(let values): values.count
        case .float32(let values): values.count
        case .argb2101010LEPacked(let values): values.count
        }
    }
}

/// Validation failures when constructing a video plane or fetching samples for a `VideoSourceDescriptor`.
public enum VideoSourceFetchError: Error, Hashable, Sendable {
    /// Width or height is outside `1...VideoSourceDescriptor.maximumDimension`, or components is outside `1...4`.
    case invalidPlaneDimensions(width: Int, height: Int, components: Int)
    /// The storage format requires a fixed component count (for example, 4 for packed ARGB2101010).
    case invalidComponentCount(expected: Int, actual: Int)
    /// The row stride in elements is smaller than one packed row of texels.
    case strideTooSmall(stride: Int, minimum: Int)
    /// The backing element array is shorter than `stride * (height - 1) + elementsPerRow` (or the size overflows).
    case bufferTooShort(count: Int, required: Int)
    /// The number of planes disagrees with `descriptor.planes.count`.
    case planeCountMismatch(expected: Int, actual: Int)
    /// A plane's width, height or component count disagrees with `descriptor.planes[plane]`.
    case planeDescriptorMismatch(plane: Int, expected: VideoPlaneDescriptor, actual: VideoPlaneDescriptor)
    /// A plane's element type does not match the descriptor's layout and sample packing.
    case incompatibleElementType(
        plane: Int, layout: VideoPlaneLayout, packing: SamplePacking, actual: VideoPlaneElementType
    )
    /// A single-texel probe coordinate lies outside `[0, width) × [0, height)`.
    case coordinateOutOfBounds(x: Int, y: Int, width: Int, height: Int)
}

/// One validated plane of a decoded video frame in host memory.
public struct VideoSourcePlane: Hashable, Sendable {
    public let width: Int
    public let height: Int
    public let components: Int
    /// Row stride in storage elements (`UInt8`, `UInt16`, `Float16`, `Float`, or packed `UInt32` words).
    public let stride: Int
    public let storage: VideoPlaneStorage

    /// Plane dimensions and component count matching `VideoSourceDescriptor.planes`.
    public var descriptor: VideoPlaneDescriptor {
        VideoPlaneDescriptor(width: width, height: height, components: components)
    }

    public var elementType: VideoPlaneElementType { storage.elementType }

    /// Creates and validates one plane buffer before any sample is read.
    ///
    /// - Parameters:
    ///   - width: Plane width in texels (`1...VideoSourceDescriptor.maximumDimension`).
    ///   - height: Plane height in texels (`1...VideoSourceDescriptor.maximumDimension`).
    ///   - components: Components per texel (`1...4`; must be `4` for `.argb2101010LEPacked`).
    ///   - stride: Row stride in storage elements. Defaults to one tightly packed row (`width * components`
    ///     for scalar storages, `width` for `.argb2101010LEPacked`).
    ///   - storage: Backing elements; must contain at least `stride * (height - 1) + elementsPerRow` elements.
    public init(
        width: Int,
        height: Int,
        components: Int,
        stride: Int? = nil,
        storage: VideoPlaneStorage
    ) throws(VideoSourceFetchError) {
        guard (1...VideoSourceDescriptor.maximumDimension).contains(width),
              (1...VideoSourceDescriptor.maximumDimension).contains(height),
              (1...4).contains(components)
        else {
            throw .invalidPlaneDimensions(width: width, height: height, components: components)
        }
        let elementsPerTexel: Int
        switch storage {
        case .argb2101010LEPacked:
            guard components == 4 else { throw .invalidComponentCount(expected: 4, actual: components) }
            elementsPerTexel = 1
        case .uInt8, .uInt16, .float16, .float32:
            elementsPerTexel = components
        }
        let elementsPerRow = width * elementsPerTexel
        let resolvedStride = stride ?? elementsPerRow
        guard resolvedStride >= elementsPerRow else {
            throw .strideTooSmall(stride: resolvedStride, minimum: elementsPerRow)
        }
        let (priorRows, mulOverflow) = resolvedStride.multipliedReportingOverflow(by: height - 1)
        let (requiredCount, addOverflow) = priorRows.addingReportingOverflow(elementsPerRow)
        guard !mulOverflow, !addOverflow else {
            throw .bufferTooShort(count: storage.count, required: Int.max)
        }
        guard storage.count >= requiredCount else {
            throw .bufferTooShort(count: storage.count, required: requiredCount)
        }
        self.width = width
        self.height = height
        self.components = components
        self.stride = resolvedStride
        self.storage = storage
    }

    public init(
        width: Int, height: Int, components: Int, stride: Int? = nil, uInt8 values: [UInt8]
    ) throws(VideoSourceFetchError) {
        try self.init(width: width, height: height, components: components, stride: stride, storage: .uInt8(values))
    }

    public init(
        width: Int, height: Int, components: Int, stride: Int? = nil, uInt16 values: [UInt16]
    ) throws(VideoSourceFetchError) {
        try self.init(width: width, height: height, components: components, stride: stride, storage: .uInt16(values))
    }

    public init(
        width: Int, height: Int, components: Int, stride: Int? = nil, float16 values: [Float16]
    ) throws(VideoSourceFetchError) {
        try self.init(width: width, height: height, components: components, stride: stride, storage: .float16(values))
    }

    public init(
        width: Int, height: Int, components: Int, stride: Int? = nil, float32 values: [Float]
    ) throws(VideoSourceFetchError) {
        try self.init(width: width, height: height, components: components, stride: stride, storage: .float32(values))
    }

    public init(
        width: Int, height: Int, stride: Int? = nil, argb2101010LEPacked words: [UInt32]
    ) throws(VideoSourceFetchError) {
        try self.init(
            width: width, height: height, components: 4, stride: stride, storage: .argb2101010LEPacked(words))
    }

    /// Reads a 1-component texel at `(x, y)` as a normalized `Double`. Caller guarantees in-bounds coordinates
    /// and `components == 1`.
    fileprivate func readScalar(x: Int, y: Int) -> Double {
        let index = y * stride + x
        switch storage {
        case .uInt8(let values): return Double(values[index]) / 255.0
        case .uInt16(let values): return Double(values[index]) / 65535.0
        case .float16(let values): return Double(values[index])
        case .float32(let values): return Double(values[index])
        case .argb2101010LEPacked:
            preconditionFailure("ARGB2101010LEPacked planes always carry four components.")
        }
    }

    /// Reads a 2-component texel at `(x, y)` as normalized `Double` values. Caller guarantees in-bounds
    /// coordinates and `components == 2`.
    fileprivate func readPair(x: Int, y: Int) -> SIMD2<Double> {
        let base = y * stride + x * 2
        switch storage {
        case .uInt8(let values):
            return SIMD2(Double(values[base]) / 255.0, Double(values[base + 1]) / 255.0)
        case .uInt16(let values):
            return SIMD2(Double(values[base]) / 65535.0, Double(values[base + 1]) / 65535.0)
        case .float16(let values):
            return SIMD2(Double(values[base]), Double(values[base + 1]))
        case .float32(let values):
            return SIMD2(Double(values[base]), Double(values[base + 1]))
        case .argb2101010LEPacked:
            preconditionFailure("ARGB2101010LEPacked planes always carry four components.")
        }
    }

    /// Reads a 4-component texel at `(x, y)` as normalized `Double` values in Metal texture lane order.
    /// Caller guarantees in-bounds coordinates and `components == 4`.
    fileprivate func readQuad(x: Int, y: Int) -> SIMD4<Double> {
        switch storage {
        case .uInt8(let values):
            let base = y * stride + x * 4
            return SIMD4(
                Double(values[base]) / 255.0,
                Double(values[base + 1]) / 255.0,
                Double(values[base + 2]) / 255.0,
                Double(values[base + 3]) / 255.0)
        case .uInt16(let values):
            let base = y * stride + x * 4
            return SIMD4(
                Double(values[base]) / 65535.0,
                Double(values[base + 1]) / 65535.0,
                Double(values[base + 2]) / 65535.0,
                Double(values[base + 3]) / 65535.0)
        case .float16(let values):
            let base = y * stride + x * 4
            return SIMD4(
                Double(values[base]),
                Double(values[base + 1]),
                Double(values[base + 2]),
                Double(values[base + 3]))
        case .float32(let values):
            let base = y * stride + x * 4
            return SIMD4(
                Double(values[base]),
                Double(values[base + 1]),
                Double(values[base + 2]),
                Double(values[base + 3]))
        case .argb2101010LEPacked(let words):
            return Self.unpackARGB2101010LE(words[y * stride + x])
        }
    }

    /// Unpacks one little-endian `kCVPixelFormatType_ARGB2101010LEPacked` (`'l10r'`) word into `(R, G, B, A)`.
    ///
    /// CoreVideo's `CVPixelBuffer.h` defines `'l10r'` as little-endian full-range ARGB2101010; its pixel format
    /// description specifies `GL_BGRA` with `GL_UNSIGNED_INT_2_10_10_10_REV` and opaque black `0xC0000000`
    /// (matching Metal `bgr10a2Unorm`): bits 30–31 alpha, bits 20–29 red, bits 10–19 green, bits 0–9 blue.
    private static func unpackARGB2101010LE(_ word: UInt32) -> SIMD4<Double> {
        let b = Double(word & 0x3FF) / 1023.0
        let g = Double((word >> 10) & 0x3FF) / 1023.0
        let r = Double((word >> 20) & 0x3FF) / 1023.0
        let a = Double((word >> 30) & 0x3) / 3.0
        return SIMD4(r, g, b, a)
    }
}

/// CPU `Double` reference source fetch for a `VideoSourceDescriptor` and its validated plane buffers.
///
/// Matches the lane contract of Metal's `prismFetchSource`:
/// - `.biPlanarYCbCr` and `.packedYCbCr422` → `(Y′, Cb, Cr, 1)` with sited chroma upsampling
///   for 4:2:2 and 4:2:0;
/// - `.interleavedAYCbCr` → `(Y′, Cb, Cr, hasAlpha ? A : 1)`;
/// - `.interleavedRGBA` → `(R, G, B, hasAlpha ? A : 1)`.
///
/// Returned values are normalized texture reads, not range-decoded; apply `descriptor.signalStages(behavior:)`
/// (or call `fetchRGB`) to decode packing, range and matrix into straight R′G′B′.
public struct VideoSourceFetch: Hashable, Sendable {
    public let descriptor: VideoSourceDescriptor
    public let planes: [VideoSourcePlane]
    public let behavior: VideoBehaviorVersion
    public let math: VideoMath
    private let chromaOrigin: SIMD2<Double>

    /// Validates `planes` against `descriptor` (count, dimensions, component counts and element types).
    public init(
        descriptor: VideoSourceDescriptor,
        planes: [VideoSourcePlane],
        behavior: VideoBehaviorVersion = .v1
    ) throws(VideoSourceFetchError) {
        try self.init(descriptor: descriptor, planes: planes, math: behavior.math)
    }

    init(descriptor: VideoSourceDescriptor, planes: [VideoSourcePlane], math: VideoMath) throws(VideoSourceFetchError) {
        let expectedPlanes = descriptor.planes
        guard planes.count == expectedPlanes.count else {
            throw .planeCountMismatch(expected: expectedPlanes.count, actual: planes.count)
        }
        for (index, (plane, expected)) in zip(planes, expectedPlanes).enumerated() {
            guard plane.descriptor == expected else {
                throw .planeDescriptorMismatch(plane: index, expected: expected, actual: plane.descriptor)
            }
            guard Self.isCompatible(plane.elementType, layout: descriptor.layout, packing: descriptor.packing) else {
                throw .incompatibleElementType(
                    plane: index, layout: descriptor.layout, packing: descriptor.packing, actual: plane.elementType)
            }
        }
        self.descriptor = descriptor
        self.planes = planes
        self.behavior = math.base
        self.math = math
        self.chromaOrigin = descriptor.chromaOffset(behavior: math.base)
    }

    /// Fetches one full-resolution normalized sample at luma texel `(x, y)`.
    public func fetch(x: Int, y: Int) throws(VideoSourceFetchError) -> SIMD4<Double> {
        guard (0..<descriptor.width).contains(x), (0..<descriptor.height).contains(y) else {
            throw .coordinateOutOfBounds(x: x, y: y, width: descriptor.width, height: descriptor.height)
        }
        return fetchUnchecked(x: x, y: y)
    }

    /// Fetches every texel of the frame in row-major order (`descriptor.width * descriptor.height` samples).
    public func fetch() -> [SIMD4<Double>] {
        let width = descriptor.width
        let height = descriptor.height
        var output = [SIMD4<Double>]()
        output.reserveCapacity(width * height)
        for y in 0..<height {
            for x in 0..<width {
                output.append(fetchUnchecked(x: x, y: y))
            }
        }
        return output
    }

    /// Fetches texel `(x, y)` and evaluates `math.signalStages(for:)` through
    /// `TransformPlan.referenceEvaluate(_:)` to produce straight R′G′B′ with alpha in lane 3.
    public func fetchRGB(x: Int, y: Int) throws -> SIMD4<Double> {
        let sample = try fetch(x: x, y: y)
        let stages = try math.signalStages(for: descriptor)
        let plan = try TransformPlan(inputs: 3, stages: stages)
        return try plan.referenceEvaluate(sample)
    }

    /// Fetches every texel in row-major order and evaluates `math.signalStages(for:)` through
    /// `TransformPlan.referenceEvaluate(_:)` to produce straight R′G′B′ with alpha in lane 3.
    public func fetchRGB() throws -> [SIMD4<Double>] {
        let stages = try math.signalStages(for: descriptor)
        let plan = try TransformPlan(inputs: 3, stages: stages)
        let width = descriptor.width
        let height = descriptor.height
        var output = [SIMD4<Double>]()
        output.reserveCapacity(width * height)
        for y in 0..<height {
            for x in 0..<width {
                output.append(try plan.referenceEvaluate(fetchUnchecked(x: x, y: y)))
            }
        }
        return output
    }

    private func fetchUnchecked(x: Int, y: Int) -> SIMD4<Double> {
        switch descriptor.layout {
        case .biPlanarYCbCr:
            let luma = planes[0].readScalar(x: x, y: y)
            let chroma = sampleChroma(x: x, y: y)
            return SIMD4(luma, chroma.x, chroma.y, 1.0)
        case .interleavedAYCbCr:
            // Plane 0 stores [A, Y′, Cb, Cr] per pixel (CoreVideo 4444AYpCbCr16 / 4444AYpCbCrFloat).
            let texel = planes[0].readQuad(x: x, y: y)
            return SIMD4(texel.y, texel.z, texel.w, descriptor.hasAlpha ? texel.x : 1.0)
        case .interleavedRGBA:
            let texel = planes[0].readQuad(x: x, y: y)
            return SIMD4(texel.x, texel.y, texel.z, descriptor.hasAlpha ? texel.w : 1.0)
        case .packedYCbCr422:
            let texel = planes[0].readQuad(x: x / 2, y: y)
            let luma = x.isMultiple(of: 2) ? texel.y : texel.w
            let chroma = sampleChroma(x: x, y: y)
            return SIMD4(luma, chroma.x, chroma.y, 1.0)
        }
    }

    /// Sited chroma upsampling for bi-planar and packed Y′CbCr.
    ///
    /// Behavior `.v1` uses bilinear interpolation with clamp-to-edge on the chroma plane:
    /// - Chroma texel `(i, j)` has its center at luma coordinates `(o.x + s.x · i, o.y + s.y · j)`,
    ///   where `o = descriptor.chromaOffset(behavior:)` and `s = (2, 1)` for 4:2:2, `(2, 2)` for 4:2:0.
    /// - For luma texel `(x, y)`: `u = (x − o.x) / s.x`, `v = (y − o.y) / s.y`;
    ///   `i0 = floor(u)`, `j0 = floor(v)`, `fx = u − i0`, `fy = v − j0`.
    /// - Sample `(i0, j0)`, `(i0 + 1, j0)`, `(i0, j0 + 1)`, `(i0 + 1, j0 + 1)` clamped to
    ///   `[0, chromaWidth − 1] × [0, chromaHeight − 1]`, and blend via separable linear interpolation
    ///   `top = c00 + fx·(c10 − c00)`, `bottom = c01 + fx·(c11 − c01)`, `top + fy·(bottom − top)`,
    ///   which is algebraically equal to `(1−fx)(1−fy)·c00 + fx(1−fy)·c10 + (1−fx)fy·c01 + fx·fy·c11`
    ///   and preserves flat fields bit-for-bit.
    private func sampleChroma(x: Int, y: Int) -> SIMD2<Double> {
        let packed = descriptor.layout == .packedYCbCr422
        let chromaPlane = planes[packed ? 0 : 1]
        switch descriptor.chroma {
        case .yuv444:
            return chromaPlane.readPair(x: x, y: y)
        case .yuv422, .yuv420:
            switch behavior {
            case .v1:
                let scaleX = 2.0
                let scaleY = descriptor.chroma == .yuv420 ? 2.0 : 1.0
                let u = (Double(x) - chromaOrigin.x) / scaleX
                let v = (Double(y) - chromaOrigin.y) / scaleY
                let i0 = Int(floor(u))
                let j0 = Int(floor(v))
                let fx = u - Double(i0)
                let fy = v - Double(j0)
                let maxX = chromaPlane.width - 1
                let maxY = chromaPlane.height - 1
                let x0 = min(max(i0, 0), maxX)
                let x1 = min(max(i0 + 1, 0), maxX)
                let y0 = min(max(j0, 0), maxY)
                let y1 = min(max(j0 + 1, 0), maxY)

                func readChroma(_ x: Int, _ y: Int) -> SIMD2<Double> {
                    if packed {
                        let texel = chromaPlane.readQuad(x: x, y: y)
                        return SIMD2(texel.x, texel.z)
                    }
                    return chromaPlane.readPair(x: x, y: y)
                }

                let c00 = readChroma(x0, y0)
                let top = fx == 0 ? c00 : c00 + fx * (readChroma(x1, y0) - c00)
                if fy == 0 { return top }
                let c01 = readChroma(x0, y1)
                let bottom = fx == 0 ? c01 : c01 + fx * (readChroma(x1, y1) - c01)
                return top + fy * (bottom - top)
            }
        }
    }

    private static func isCompatible(
        _ elementType: VideoPlaneElementType, layout: VideoPlaneLayout, packing: SamplePacking
    ) -> Bool {
        switch (packing, elementType) {
        case (.native(bits: 8), .uInt8):
            return true
        case (.native(bits: 10), .argb2101010LEPacked):
            return layout == .interleavedRGBA
        case (.native(bits: 16), .uInt16):
            return true
        case (.msbPacked(bits: 10), .uInt16), (.msbPacked(bits: 12), .uInt16):
            return true
        case (.normalizedFloat, .float16), (.normalizedFloat, .float32):
            return true
        default:
            return false
        }
    }
}
