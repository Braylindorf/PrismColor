import Foundation
import PrismColorCore
import Synchronization

/// A 3D lookup table that soft-proofs document RGB: each entry is an RGB colour separated for the press and
/// previewed back, so the canvas can show RGB artwork and placed images as they will print.
///
/// Layout matches a Metal `.type3D` texture of `gridSize`³ texels in `.rgba16Unorm`: red varies fastest
/// (texture x), then green (y), then blue (z); alpha is always 1. Input and output are encoded (not linear)
/// values in the document's RGB working space. Sample it at `(rgb * (gridSize - 1) + 0.5) / gridSize` with
/// linear filtering and clamp-to-edge addressing.
public struct SoftProofTable: Sendable, Hashable {
    public let gridSize: Int
    /// RGBA, 16-bit unsigned normalized, `gridSize`³ entries, tightly packed.
    public let rgba16: [UInt16]

    /// Bytes per row for `MTLTexture.replace(region:…, bytesPerRow:bytesPerImage:)`.
    public var bytesPerRow: Int { gridSize * 4 * MemoryLayout<UInt16>.stride }
    /// Bytes per z slice.
    public var bytesPerImage: Int { bytesPerRow * gridSize }

    /// The same table as 32-bit floats (RGBA, for `.rgba32Float`).
    public var rgba32Float: [Float] { rgba16.map { Float($0) / 65535 } }

    /// The proofed colour for an encoded RGB value, interpolated trilinearly as the GPU does.
    public func lookup(r: Double, g: Double, b: Double) -> (r: Double, g: Double, b: Double) {
        let n = gridSize - 1
        func split(_ v: Double) -> (Int, Double) {
            let x = min(max(v.isFinite ? v : 0, 0), 1) * Double(n)
            let i = min(Int(x), n - 1)
            return (i, x - Double(i))
        }
        let (ri, rf) = split(r)
        let (gi, gf) = split(g)
        let (bi, bf) = split(b)
        var out = (0.0, 0.0, 0.0)
        for dz in 0...1 {
            for dy in 0...1 {
                for dx in 0...1 {
                    let w = (dx == 0 ? 1 - rf : rf) * (dy == 0 ? 1 - gf : gf) * (dz == 0 ? 1 - bf : bf)
                    let base = (((bi + dz) * gridSize + (gi + dy)) * gridSize + (ri + dx)) * 4
                    out.0 += w * Double(rgba16[base]) / 65535
                    out.1 += w * Double(rgba16[base + 1]) / 65535
                    out.2 += w * Double(rgba16[base + 2]) / 65535
                }
            }
        }
        return out
    }
}

extension SoftProofTable {
    /// Endpoint handling for normalized press inks before the preview leg.
    public enum InkSnap: Hashable, Sendable {
        /// Snap below 0.0005 to zero and above 0.9995 to one.
        case endpoints
        /// Keep the bounded separation values, including near-endpoint inks.
        case none
    }

    /// Builds an encoded RGB round trip with endpoint ink snapping and 16-bit output quantization.
    public init(gridSize: Int = 33, separate: ([Float]) throws -> [Float], preview: ([Float]) throws -> [Float]) throws
    {
        try self.init(gridSize: gridSize, inkSnap: .endpoints, separate: separate, preview: preview)
    }

    /// Builds a proof table with the requested ink endpoint handling.
    public init(
        gridSize: Int = 33, inkSnap: InkSnap,
        separate: ([Float]) throws -> [Float], preview: ([Float]) throws -> [Float]
    ) throws {
        let n = min(max(gridSize, 2), 129)
        let count = n * n * n
        let step = 1 / Float(n - 1)
        var rgb = [Float]()
        rgb.reserveCapacity(count * 3)
        for b in 0..<n {
            for g in 0..<n {
                for r in 0..<n {
                    rgb.append(Float(r) * step)
                    rgb.append(Float(g) * step)
                    rgb.append(Float(b) * step)
                }
            }
        }
        func unit(_ value: Float) -> Double { value.isFinite ? min(max(Double(value), 0), 1) : 0 }
        let inks = try separate(rgb)
        guard inks.count == count * 4 else { throw ColorError("Expected four process channels per proof cell.") }
        let proof = try preview(
            inks.map {
                let x = unit($0)
                guard inkSnap == .endpoints else { return Float(x) }
                return Float(x < 0.0005 ? 0 : (x > 0.9995 ? 1 : x))
            })
        guard proof.count == count * 3 else { throw ColorError("Expected RGB proof values.") }
        var table = [UInt16](repeating: 65535, count: count * 4)
        for i in 0..<count { for c in 0..<3 { table[i * 4 + c] = UInt16((unit(proof[i * 3 + c]) * 65535).rounded()) } }
        self.init(gridSize: n, rgba16: table)
    }
}

/// Thread-safe reuse by exact profile identities, options in both directions, and effective grid size.
public final class SoftProofCache: Sendable {
    private struct Key: Hashable {
        let rgb, cmyk: String
        let separation, preview: ConversionOptions
        let size: Int
        let inkSnap: SoftProofTable.InkSnap
    }
    private let entries = Mutex<[Key: SoftProofTable]>([:])
    public init() {}

    public func table(
        separation: any ProfileBatchConversion, preview: any ProfileBatchConversion,
        gridSize: Int = 33
    ) throws -> SoftProofTable {
        try table(separation: separation, preview: preview, gridSize: gridSize, inkSnap: .endpoints)
    }

    /// Caches the proof using the selected endpoint handling as part of its key.
    public func table(
        separation: any ProfileBatchConversion, preview: any ProfileBatchConversion,
        gridSize: Int = 33, inkSnap: SoftProofTable.InkSnap
    ) throws -> SoftProofTable {
        guard separation.sourceProfile.colorModel == .rgb, separation.destinationProfile.colorModel == .cmyk,
            separation.sourceProfile == preview.destinationProfile,
            separation.destinationProfile == preview.sourceProfile
        else {
            throw ColorError("Expected a matched RGB-to-CMYK separation and CMYK-to-RGB preview.")
        }
        let key = Key(
            rgb: separation.sourceProfile.digest, cmyk: separation.destinationProfile.digest,
            separation: separation.options, preview: preview.options, size: min(max(gridSize, 2), 129), inkSnap: inkSnap)
        if let hit = entries.withLock({ $0[key] }) { return hit }
        let made = try SoftProofTable(gridSize: key.size, inkSnap: inkSnap, separate: separation.convert, preview: preview.convert)
        return entries.withLock {
            if let raced = $0[key] { return raced }
            if $0.count >= 16 { $0.removeAll(keepingCapacity: true) }
            $0[key] = made
            return made
        }
    }
}
