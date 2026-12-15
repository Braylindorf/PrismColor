import Foundation

/// Why a bake request or a table conversion was rejected. Every check runs before the lattice is allocated,
/// except the finiteness of sampled outputs, which is checked before the table is built.
public enum LUTBakeError: Error, Hashable, Sendable, LocalizedError {
    /// The cube grid is outside `BakedLUT.gridSizes`.
    case invalidGridSize(Int)
    /// The log2 shaper's stops or knot count are invalid; the message names the rule.
    case invalidShaper(String)
    /// The plan must take and return three channels.
    case planWidth(inputs: Int, outputs: Int)
    /// The CPU reference cannot evaluate a stage of the plan; the message is its diagnostic.
    case unsupportedStage(String)
    /// The first lattice point, in red-fastest order, whose output does not convert to a finite Float32:
    /// its lattice index, the plan input there and the plan's output.
    case nonFiniteSample(lattice: SIMD3<Int>, input: SIMD3<Double>, output: SIMD3<Double>)

    public var errorDescription: String? {
        switch self {
        case .invalidGridSize(let n): "A baked cube needs 2 through 129 points per axis, not \(n)."
        case .invalidShaper(let message): message
        case .planWidth(let inputs, let outputs):
            "A baked plan must take and return three channels, not \(inputs) → \(outputs)."
        case .unsupportedStage(let message): "The plan cannot be sampled on the CPU: \(message)"
        case .nonFiniteSample(let lattice, let input, let output):
            "Lattice point (\(lattice.x), \(lattice.y), \(lattice.z)) at input \(input) gives \(output), "
                + "which is not finite in Float32."
        }
    }
}

/// A three-channel `TransformPlan` sampled on the CPU `Double` reference (`TransformPlan.referenceEvaluate`)
/// into a `FloatLookupTable`: an equally spaced cube, preceded by a log2 shaper for scene-linear input.
///
/// The input rule says how the table addresses its input:
/// - `.codeValues` — code values in [0, 1], such as camera log or display codes: no shaper, and the cube's
///   domain is [0, 1]. Cube node `j` samples the plan at `j / (N − 1)`.
/// - `.sceneLinear(_:)` — scene-linear light: a `LogShaper` maps [0.18 · 2^−stopsBelow, 0.18 · 2^stopsAbove]
///   onto [0, 1] by log2 exposure — its knots, equally spaced in linear light as every float shaper's are,
///   store (log2(x / 0.18) + stopsBelow) / (stopsBelow + stopsAbove) — and the cube (domain [0, 1]) receives
///   its output. Cube node `j` samples the plan at the linear value the stored
///   shaper maps to `j / (N − 1)`, found by inverting its piecewise-linear Float32 knots, so the composed
///   table reproduces the plan at every node.
///
/// Inputs outside the domain clamp to its edges as `FloatLookupTable` defines: under the scene-linear rule,
/// values below 0.18 · 2^−stopsBelow, zero and negative values included, take the output at the lower edge.
/// The plan's alpha lane is not sampled; a baked table carries alpha through like every float LUT.
///
/// Work is N³ plan evaluations (2,146,689 at 129³), split by blue plane with `DispatchQueue.concurrentPerform`.
/// Each lattice point is evaluated independently and written to its own slot, so the result does not depend
/// on scheduling. In a release build on an 8-core Apple M1 Pro, the ACES 2.0 preset bakes 65³ in 0.5 s and
/// 129³ in 4 s, and the Prism Filmic preset 129³ in 0.85 s; debug builds take about 6.5 times as long.
public struct BakedLUT: Hashable, Sendable {
    public static let gridSizes = 2...129

    /// A log2 shaper on scene-linear light around 0.18.
    public struct LogShaper: Hashable, Sendable {
        /// Scene-linear middle gray, the shaper's reference point.
        public static let middleGray = 0.18
        /// Stops below middle gray: the domain starts at 0.18 · 2^−stopsBelow.
        public let stopsBelow: Double
        /// Stops above middle gray: the domain ends at 0.18 · 2^stopsAbove.
        public let stopsAbove: Double
        /// Equally spaced knots across the linear domain.
        public let size: Int

        /// The default spans 0.18 · 2^−12 ≈ 4.39e-5 through 0.18 · 2^10 = 184.32 with 65,536 knots.
        /// Each stop count is in 0…64 and their sum is positive; the knot count is 2…65,536.
        public init(stopsBelow: Double = 12, stopsAbove: Double = 10, size: Int = 65_536) throws(LUTBakeError) {
            guard stopsBelow.isFinite, stopsAbove.isFinite, (0...64).contains(stopsBelow),
                  (0...64).contains(stopsAbove), stopsBelow + stopsAbove > 0 else {
                throw .invalidShaper("A log2 shaper needs 0 through 64 stops on each side of 0.18, with a positive total.")
            }
            guard FloatLookupTable.Shaper.sizes.contains(size) else {
                throw .invalidShaper("A log2 shaper needs 2 through 65,536 knots, not \(size).")
            }
            self.stopsBelow = stopsBelow
            self.stopsAbove = stopsAbove
            self.size = size
        }

        /// The lower domain edge as the table stores it.
        public var domainMin: Float { Float(Self.middleGray * exp2(-stopsBelow)) }
        /// The upper domain edge as the table stores it.
        public var domainMax: Float { Float(Self.middleGray * exp2(stopsAbove)) }

        /// (log2(x / 0.18) + stopsBelow) / (stopsBelow + stopsAbove), the position in the cube's [0, 1].
        public func position(_ x: Double) -> Double {
            (log2(x / Self.middleGray) + stopsBelow) / (stopsBelow + stopsAbove)
        }

        /// The stored knots: `position` at each equally spaced Float32 domain knot, rounded to Float32,
        /// with the end knots pinned to exactly 0 and 1. Throws when two neighbours round to the same Float32.
        fileprivate func knots() throws(LUTBakeError) -> [Float] {
            let lo = Double(domainMin), hi = Double(domainMax)
            let last = size - 1
            var knots = [Float](repeating: 0, count: size)
            for k in 1..<last {
                knots[k] = Float(position(lo + (hi - lo) * (Double(k) / Double(last))))
            }
            knots[last] = 1
            for k in 1..<size where !(knots[k] > knots[k - 1]) {
                throw .invalidShaper("Log2 shaper knots \(k - 1) and \(k) round to the same Float32; "
                                     + "use fewer knots or fewer stops.")
            }
            return knots
        }
    }

    /// How a baked table addresses its input.
    public enum Input: Hashable, Sendable {
        /// Code values in [0, 1]: no shaper.
        case codeValues
        /// Scene-linear light through a log2 shaper.
        case sceneLinear(LogShaper)
    }

    public let input: Input
    public let gridSize: Int
    public let behavior: VideoBehaviorVersion
    /// The baked table: the shaper (scene-linear input only), then the cube.
    public let table: FloatLookupTable

    /// Samples `plan` at every lattice point. Validates the grid and the plan's width, then evaluates the
    /// first lattice point to reject stages the CPU reference cannot run, before allocating the lattice;
    /// every output must convert to a finite Float32 before the table is built.
    public init(plan: TransformPlan, gridSize: Int, input: Input = .codeValues,
                interpolation: FloatLookupTable.Interpolation = .trilinear,
                behavior: VideoBehaviorVersion = .v1) throws(LUTBakeError) {
        guard Self.gridSizes.contains(gridSize) else { throw .invalidGridSize(gridSize) }
        guard plan.inputs == 3, plan.outputs == 3 else { throw .planWidth(inputs: plan.inputs, outputs: plan.outputs) }
        switch behavior {
        case .v1, .v2:
            let (shaper, nodes) = try Self.axis(input, gridSize: gridSize)
            do {
                _ = try plan.referenceEvaluate(SIMD4(nodes[0], nodes[0], nodes[0], 1))
            } catch {
                throw .unsupportedStage((error as? ColorError)?.message ?? String(describing: error))
            }
            let samples = try Self.sample(plan, nodes: nodes)
            do {
                let cube = try FloatLookupTable.Cube(gridSize: gridSize, samples: samples, interpolation: interpolation)
                table = try FloatLookupTable(shaper: shaper, cube: cube)
            } catch {
                // Counts, domains and finiteness are established above, so construction cannot fail.
                preconditionFailure("A validated bake failed to build its table: \(error)")
            }
        }
        self.input = input
        self.gridSize = gridSize
        self.behavior = behavior
    }

    /// The table as a one-stage plan on straight RGB, alpha carried through.
    public func transformPlan() throws -> TransformPlan {
        try TransformPlan(inputs: 3, stages: [.floatLookup(table)])
    }

    /// The shaper, if any, and the plan input at each cube node along one axis.
    private static func axis(_ input: Input, gridSize n: Int) throws(LUTBakeError)
        -> (FloatLookupTable.Shaper?, [Double]) {
        let last = Double(n - 1)
        switch input {
        case .codeValues:
            return (nil, (0..<n).map { Double($0) / last })
        case .sceneLinear(let log):
            let knots = try log.knots()
            let lo = Double(log.domainMin), hi = Double(log.domainMax)
            let knotSpan = Double(knots.count - 1)
            // Invert the piecewise-linear stored shaper: the node at c lies in the knot interval holding c.
            var k = 0
            let nodes = (0..<n).map { j -> Double in
                let c = Double(j) / last
                while k < knots.count - 2, Double(knots[k + 1]) <= c { k += 1 }
                let a = Double(knots[k]), b = Double(knots[k + 1])
                let t = min(max((c - a) / (b - a), 0), 1)
                return lo + (hi - lo) * ((Double(k) + t) / knotSpan)
            }
            let shaper: FloatLookupTable.Shaper
            do {
                shaper = try FloatLookupTable.Shaper(
                    samples: knots.map { SIMD3(repeating: $0) }, domainMin: SIMD3(repeating: log.domainMin),
                    domainMax: SIMD3(repeating: log.domainMax))
            } catch {
                throw .invalidShaper("The log2 shaper's domain does not fit Float32: \(error)")
            }
            return (shaper, nodes)
        }
    }

    /// Evaluates the lattice in red-fastest order, one blue plane per work item.
    private static func sample(_ plan: TransformPlan, nodes: [Double]) throws(LUTBakeError) -> [SIMD3<Float>] {
        let n = nodes.count
        let plane = n * n
        // Per plane: the first failing index within it, or `plane` when every sample converted.
        var firstFailure = [Int](repeating: plane, count: n)
        let samples = [SIMD3<Float>](unsafeUninitializedCapacity: plane * n) { buffer, count in
            firstFailure.withUnsafeMutableBufferPointer { failures in
                // Each work item writes only its own plane and its own failure slot.
                guard let sampleBase = buffer.baseAddress, let failureBase = failures.baseAddress else { return }
                let sampleAddress = UInt(bitPattern: sampleBase)
                let failureAddress = UInt(bitPattern: failureBase)
                DispatchQueue.concurrentPerform(iterations: n) { b in
                    guard let output = UnsafeMutablePointer<SIMD3<Float>>(bitPattern: sampleAddress),
                          let failures = UnsafeMutablePointer<Int>(bitPattern: failureAddress) else { return }
                    var failure = plane
                    for g in 0..<n {
                        for r in 0..<n {
                            let input = SIMD4(nodes[r], nodes[g], nodes[b], 1)
                            let result = (try? plan.referenceEvaluate(input)) ?? SIMD4(repeating: .nan)
                            let value = SIMD3<Float>(Float(result.x), Float(result.y), Float(result.z))
                            let index = r + n * g
                            (output + (plane * b + index)).initialize(to: value)
                            if failure == plane, !(value.x.isFinite && value.y.isFinite && value.z.isFinite) {
                                failure = index
                            }
                        }
                    }
                    failures[b] = failure
                }
            }
            count = plane * n
        }
        if let b = firstFailure.firstIndex(where: { $0 < plane }) {
            let index = firstFailure[b]
            let r = index % n, g = index / n
            let input = SIMD3(nodes[r], nodes[g], nodes[b])
            let output = (try? plan.referenceEvaluate(SIMD4(input, 1))) ?? SIMD4(repeating: .nan)
            throw .nonFiniteSample(lattice: SIMD3(r, g, b), input: input, output: SIMD3(output.x, output.y, output.z))
        }
        return samples
    }
}

// MARK: - .cube output

extension CubeLUT {
    /// The `.cube` form of a float table: its shaper as the 1D table and its cube as the 3D table, with their
    /// domains. `.cube` names no interpolation, so pass the table's to `transformPlan(interpolation:)` after
    /// reading. In the combined form the shaper may have a per-channel domain (`DOMAIN_MIN`/`DOMAIN_MAX`), but
    /// the cube's domain is one scalar range (`LUT_3D_INPUT_RANGE`), so a per-channel cube domain after a
    /// shaper throws `CubeLUT.Issue.unrepresentableCubeDomain`. Baked tables always convert.
    public init(lookupTable table: FloatLookupTable, title: String? = nil) throws {
        let shaper = try table.shaper.map {
            try Table(samples: $0.samples, domainMin: $0.domainMin, domainMax: $0.domainMax)
        }
        let cube = try table.cube.map {
            try Cube(gridSize: $0.gridSize,
                     table: Table(samples: $0.samples, domainMin: $0.domainMin, domainMax: $0.domainMax))
        }
        try self.init(title: title, shaper: shaper, cube: cube)
    }
}

extension BakedLUT {
    /// The baked table as `.cube` (`CubeLUT(lookupTable:title:)`).
    public func cubeLUT(title: String? = nil) throws -> CubeLUT {
        try CubeLUT(lookupTable: table, title: title)
    }

    /// The baked table as a CLF process list (`CLFProcessList(lookupTable:id:…)`).
    public func clfProcessList(id: String, name: String? = nil, description: String? = nil,
                               inputDescriptor: String? = nil, outputDescriptor: String? = nil) -> CLFProcessList {
        CLFProcessList(lookupTable: table, id: id, name: name, descriptions: description.map { [$0] } ?? [],
                       inputDescriptor: inputDescriptor, outputDescriptor: outputDescriptor)
    }
}

extension FloatLookupTable.Shaper {
    /// The knot counts a shaper accepts.
    static let sizes = 2...65_536
}
