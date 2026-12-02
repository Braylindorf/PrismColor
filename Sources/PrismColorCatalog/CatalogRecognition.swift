import Foundation
import PrismColorCore

extension CatalogResolver {
    /// Identifies an embedded payload for picker metadata. Keep the supplied ICC for storage and transforms.
    public func entry(matching embedded: ICCProfile) -> CatalogEntry? {
        guard let name = embedded.description else { return nil }
        // desc is outside the mutable header fields and cheaply narrows potentially large press files.
        for base in ProfileCatalog.entries where base.colorModel == embedded.colorModel {
            if name == base.displayName + " (linear light)", let linear = try? base.linearVariant(),
                let profile = try? linear.generatedProfile(), matches(embedded, profile)
            {
                return linear
            }
            if name == base.displayName, case .generated = base.provenance,
                let profile = try? base.generatedProfile(), matches(embedded, profile)
            {
                return base
            }
            guard name == base.commonName else { continue }
            if case .standardsBody(_, let pin) = base.provenance, embedded.digest == pin { return base }
            if case .available(let canonical, _) = resolve(base).availability, matches(embedded, canonical) {
                return base
            }
        }
        return nil
    }

    private func matches(_ lhs: ICCProfile, _ rhs: ICCProfile) -> Bool {
        let a = lhs.bytes, b = rhs.bytes
        guard a.count == b.count else { return false }
        // ICC.1 §7.2.18 excludes flags, intent and ID. Compare all remaining bytes, including trailing data.
        for range in [0..<44, 48..<64, 68..<84, 100..<a.count] {
            let left = (a.startIndex + range.lowerBound)..<(a.startIndex + range.upperBound)
            let right = (b.startIndex + range.lowerBound)..<(b.startIndex + range.upperBound)
            if !a[left].elementsEqual(b[right]) { return false }
        }
        return true
    }
}
