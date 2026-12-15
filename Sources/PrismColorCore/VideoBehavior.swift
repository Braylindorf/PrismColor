/// The original behavior selector. Its cases stay fixed so existing switches remain exhaustive.
/// Use the factories on VideoMath for opt-in numerical changes.
public enum VideoBehaviorVersion: Int, Hashable, Sendable, CaseIterable, Comparable {
    case v1 = 1

    public static func < (lhs: Self, rhs: Self) -> Bool { lhs.rawValue < rhs.rawValue }
}

/// A choice of numerical behavior for a document. Store `rawValue` and reject unknown values on load.
/// The original public entry points select v1. Use the same value throughout a CPU or GPU conversion.
public struct VideoMath: RawRepresentable, Hashable, Sendable {
    enum Revision: Int, Sendable { case v1 = 1, v2 = 2 }
    let revision: Revision

    public static let v1 = VideoMath(.v1)
    /// Correct packed RGB, HSL near black, narrow CLF domains and sampled Metal curves with NaN input.
    public static let v2 = VideoMath(.v2)

    private init(_ revision: Revision) { self.revision = revision }
    public var rawValue: Int { revision.rawValue }
    public init?(rawValue: Int) {
        guard let revision = Revision(rawValue: rawValue) else { return nil }
        self.init(revision)
    }

    /// Operations unchanged since v1 share the original implementation.
    package var base: VideoBehaviorVersion { .v1 }

    /// Fetches normalized samples. The selection affects packed RGB when calling `fetchRGB`.
    public func sourceFetch(
        descriptor: VideoSourceDescriptor, planes: [VideoSourcePlane]
    ) throws(VideoSourceFetchError) -> VideoSourceFetch {
        try VideoSourceFetch(descriptor: descriptor, planes: planes, math: self)
    }

    /// Builds the same signal decode used by the CPU fetch and both video kernels.
    public func signalStages(for descriptor: VideoSourceDescriptor) throws -> [TransformStage] {
        try descriptor.signalStages(math: self)
    }

    /// Converts between RGB and the selected grading space, including the HSL saturation rule.
    public func gradingConversion(_ space: GradingSpace, inverse: Bool = false) -> GradingSpaceConversion {
        GradingSpaceConversion(space, inverse: inverse, math: self)
    }

    /// Builds a qualifier whose HSL matte uses this selection on CPU and Metal.
    public func qualifier(
        space: Qualifier.Space, hue: Qualifier.Window? = nil, saturation: Qualifier.Window? = nil,
        luma: Qualifier.Window? = nil, neutralSaturation: Double? = nil, neutralHueWeight: Double = 0,
        invert: Bool = false, gamma: Double = 1
    ) throws -> Qualifier {
        try Qualifier(space: space, hue: hue, saturation: saturation, luma: luma, neutralSaturation: neutralSaturation,
                      neutralHueWeight: neutralHueWeight, invert: invert, gamma: gamma, math: self)
    }

    /// Compiles a CLF document using the selected Range and matrix precision.
    public func transformPlan(for list: CLFProcessList) throws -> TransformPlan {
        try list.transformPlan(math: self)
    }
}

extension VideoBehaviorVersion {
    package var math: VideoMath {
        switch self { case .v1: .v1 }
    }
}
