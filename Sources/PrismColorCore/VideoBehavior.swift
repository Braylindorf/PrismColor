import Foundation

/// The numerical behavior of every video operation: log curves, signal math, rendering, LUTs and scopes.
/// One version covers them all. A deliberate change to any video output adds a case; existing cases keep
/// their numbers, and `.v1` stays the default so a newer version is always opt-in.
public enum VideoBehaviorVersion: Int, Hashable, Sendable, CaseIterable, Comparable {
    case v1 = 1
    /// Full-range MSB-packed RGB, HSL near black, two-sided CLF Range precision and NaN propagation in Metal sampled curves.
    case v2 = 2

    public static func < (lhs: Self, rhs: Self) -> Bool { lhs.rawValue < rhs.rawValue }
}
