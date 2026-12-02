import CryptoKit
import Foundation
import Metal
import PrismColorCore
import Synchronization

/// Why a pipeline could not be built. Compiling the same source with the same options fails the same way,
/// so a failure stays cached until it is removed.
public struct PipelineFailure: Error, Sendable, Hashable, CustomStringConvertible {
    public enum Phase: Sendable, Hashable {
        /// The MSL source did not compile; `diagnostic` holds the compiler's messages.
        case library
        /// The library compiled but has no function with the requested name.
        case function
        /// Metal could not build the compute pipeline from the function.
        case pipeline
        /// The cache requires archive hits and the binary archive has no compiled code for the pipeline.
        case archiveMiss
        /// Adding a ready pipeline's functions to the binary archive failed; the pipeline still works.
        case archiveAdd
        /// The request was made for a different device than the cache's.
        case deviceMismatch
    }

    public let phase: Phase
    public let diagnostic: String

    public init(_ phase: Phase, diagnostic: String) {
        self.phase = phase
        self.diagnostic = diagnostic
    }

    public var description: String { "\(phase): \(diagnostic)" }
}

/// Where a pipeline stands in a `PipelineCache`.
public enum PipelineStatus: Sendable {
    /// The cache has no entry for the key.
    case notStarted
    /// A compile is in flight; use the uber kernel for this frame.
    case compiling
    case ready(any MTLComputePipelineState)
    case failed(PipelineFailure)

    /// The pipeline when ready, otherwise nil.
    public var pipeline: (any MTLComputePipelineState)? {
        if case .ready(let pipeline) = self { return pipeline }
        return nil
    }
}

/// A value snapshot of every `MTLCompileOptions` property that affects generated code. The cache compiles
/// with options rebuilt from this snapshot, so a pipeline is always built from exactly what its key hashes;
/// properties outside the snapshot keep Metal's defaults.
public struct PipelineCompileOptions: Sendable {
    public enum MacroValue: Sendable {
        case string(String)
        case number(NSNumber)
    }

    public let preprocessorMacros: [String: MacroValue]
    public let mathMode: MTLMathMode
    public let mathFloatingPointFunctions: MTLMathFloatingPointFunctions
    public let languageVersion: MTLLanguageVersion
    public let preserveInvariance: Bool
    public let optimizationLevel: MTLLibraryOptimizationLevel
    public let compileSymbolVisibility: MTLCompileSymbolVisibility
    public let allowReferencingUndefinedSymbols: Bool
    public let maxTotalThreadsPerThreadgroup: Int
    public let requiredThreadsPerThreadgroup: MTLSize
    public let enableLogging: Bool
    /// `MTLCompileOptions.floatingPointConversionRoundingMode` raw value, or nil when the OS or the SDK the
    /// package was built with lacks the property (both have it from macOS 27).
    public let floatingPointConversionRoundingMode: Int?

    /// Snapshots `options`. Throws for dynamic libraries (`libraryType` `.dynamic`) and for linked
    /// `libraries`, which a cached compute pipeline does not support, and for macro values that are not
    /// strings or numbers.
    public init(_ options: MTLCompileOptions) throws {
        guard options.libraryType == .executable else {
            throw ColorError("A cached pipeline compiles an executable library, not a dynamic library.")
        }
        guard (options.libraries ?? []).isEmpty else {
            throw ColorError("A cached pipeline does not link dynamic libraries.")
        }
        var macros = [String: MacroValue]()
        for (name, value) in options.preprocessorMacros ?? [:] {
            if let text = value as? String {
                macros[name] = .string(text)
            } else if let number = value as? NSNumber {
                macros[name] = .number(number)
            } else {
                throw ColorError("Preprocessor macro \(name) is neither a string nor a number.")
            }
        }
        preprocessorMacros = macros
        mathMode = options.mathMode
        mathFloatingPointFunctions = options.mathFloatingPointFunctions
        languageVersion = options.languageVersion
        preserveInvariance = options.preserveInvariance
        optimizationLevel = options.optimizationLevel
        compileSymbolVisibility = options.compileSymbolVisibility
        allowReferencingUndefinedSymbols = options.allowReferencingUndefinedSymbols
        maxTotalThreadsPerThreadgroup = options.maxTotalThreadsPerThreadgroup
        requiredThreadsPerThreadgroup = options.requiredThreadsPerThreadgroup
        enableLogging = options.enableLogging
        var roundingMode: Int?
        #if compiler(>=6.4)  // Xcode 27, whose SDK declares the property.
        if #available(macOS 27, *) { roundingMode = options.floatingPointConversionRoundingMode.rawValue }
        #endif
        floatingPointConversionRoundingMode = roundingMode
    }

    /// New `MTLCompileOptions` holding exactly this snapshot.
    public func makeCompileOptions() -> MTLCompileOptions {
        let options = MTLCompileOptions()
        if !preprocessorMacros.isEmpty {
            options.preprocessorMacros = preprocessorMacros.mapValues { value -> NSObject in
                switch value {
                case .string(let text): text as NSString
                case .number(let number): number
                }
            }
        }
        options.mathMode = mathMode
        options.mathFloatingPointFunctions = mathFloatingPointFunctions
        options.languageVersion = languageVersion
        options.preserveInvariance = preserveInvariance
        options.optimizationLevel = optimizationLevel
        options.compileSymbolVisibility = compileSymbolVisibility
        options.allowReferencingUndefinedSymbols = allowReferencingUndefinedSymbols
        options.maxTotalThreadsPerThreadgroup = maxTotalThreadsPerThreadgroup
        options.requiredThreadsPerThreadgroup = requiredThreadsPerThreadgroup
        options.enableLogging = enableLogging
        #if compiler(>=6.4)
        if #available(macOS 27, *), let mode = floatingPointConversionRoundingMode,
            let rounding = MTLFloatingPointConversionRoundingMode(rawValue: mode)
        {
            options.floatingPointConversionRoundingMode = rounding
        }
        #endif
        return options
    }

    /// The canonical key text for these options: one `name=value` line per property in a fixed order,
    /// then one `macro <name>=<kind>:<value>` line per macro sorted by name.
    package var keyText: String {
        var lines = [
            "languageVersion=\(languageVersion.rawValue)",
            "mathMode=\(mathMode.rawValue)",
            "mathFloatingPointFunctions=\(mathFloatingPointFunctions.rawValue)",
            "preserveInvariance=\(preserveInvariance)",
            "optimizationLevel=\(optimizationLevel.rawValue)",
            "compileSymbolVisibility=\(compileSymbolVisibility.rawValue)",
            "allowReferencingUndefinedSymbols=\(allowReferencingUndefinedSymbols)",
            "maxTotalThreadsPerThreadgroup=\(maxTotalThreadsPerThreadgroup)",
            "requiredThreadsPerThreadgroup=\(requiredThreadsPerThreadgroup.width),"
                + "\(requiredThreadsPerThreadgroup.height),\(requiredThreadsPerThreadgroup.depth)",
            "enableLogging=\(enableLogging)",
            "floatingPointConversionRoundingMode=" + (floatingPointConversionRoundingMode.map(String.init) ?? "absent"),
        ]
        for name in preprocessorMacros.keys.sorted() {
            switch preprocessorMacros[name] {
            case .string(let text): lines.append("macro \(name)=string:\(text)")
            case .number(let number):
                lines.append("macro \(name)=number:\(String(cString: number.objCType)):\(number.stringValue)")
            case nil: break
            }
        }
        return lines.joined(separator: "\n")
    }
}

/// The identity of a cached pipeline: a SHA-256 digest of the complete MSL source, the kernel function
/// name, the compile options and the device's `registryID`.
///
/// The digest covers, in order, the domain tag `PrismColor.PipelineKey.1`, then four length-prefixed fields
/// (`source`, `function`, `options`, `registryID`), each written as its UTF-8 name, a zero byte, its byte
/// count as a little-endian `UInt64` and its UTF-8 bytes. `options` is `PipelineCompileOptions`' key text
/// and `registryID` is decimal. Host data bound at encode time (the `curves` buffer, the lookup table,
/// uniforms) is not part of a pipeline and so not part of its key.
public struct PipelineKey: Hashable, Sendable, CustomStringConvertible {
    public let digest: SHA256.Digest
    public let registryID: UInt64

    public init(source: String, function: String, options: PipelineCompileOptions, registryID: UInt64) {
        var hasher = SHA256()
        hasher.update(data: Data("PrismColor.PipelineKey.1".utf8))
        for (name, value) in [("source", source), ("function", function), ("options", options.keyText),
                              ("registryID", String(registryID))] {
            let bytes = Data(value.utf8)
            hasher.update(data: Data(name.utf8) + [0])
            withUnsafeBytes(of: UInt64(bytes.count).littleEndian) { hasher.update(bufferPointer: $0) }
            hasher.update(data: bytes)
        }
        digest = hasher.finalize()
        self.registryID = registryID
    }

    /// The digest in lowercase hexadecimal.
    public var description: String { digest.map { String(format: "%02x", $0) }.joined() }
}

/// One pipeline to build: MSL source, the kernel function to build it from and the compile options, keyed
/// for one device. Build a request once and pass it every frame; building hashes the source.
public struct PipelineRequest: Sendable {
    /// The kernel `MetalProgram.source` provides for sample conversion.
    public static let programFunction = "convertSamples"

    public let source: String
    public let function: String
    public let options: PipelineCompileOptions
    public let key: PipelineKey

    /// Throws for an empty source or function name and for options `PipelineCompileOptions` rejects.
    public init(
        source: String, function: String, options: MTLCompileOptions = VideoUniforms.compileOptions(),
        device: any MTLDevice
    ) throws {
        guard !source.isEmpty, !function.isEmpty else {
            throw ColorError("A pipeline request needs MSL source and a function name.")
        }
        self.source = source
        self.function = function
        self.options = try PipelineCompileOptions(options)
        key = PipelineKey(source: source, function: function, options: self.options, registryID: device.registryID)
    }

    /// The fused sample-conversion kernel of `program` (`convertSamples` in `program.source`). Bind the
    /// program's `table` and `coefficients` as `MetalResources.bindTables` does.
    public init(
        _ program: MetalProgram, options: MTLCompileOptions = VideoUniforms.compileOptions(), device: any MTLDevice
    ) throws {
        try self.init(source: program.source, function: Self.programFunction, options: options, device: device)
    }
}

/// Compiles compute pipelines off the calling thread and caches them for one device. Make one per device an
/// app renders with (one per app on a single-GPU Mac) and share it; it is safe to use from any thread.
///
/// Requests for the same key compile once, however many callers ask at the same time. A render thread calls
/// `prepare(_:)` every frame: it never waits, starts the compile on first use and returns the pipeline once
/// it is ready, so the caller runs the uber kernel until then. `pipeline(_:)` waits for it instead.
///
/// The cache holds at most `capacity` entries: when a new entry would exceed that, it drops the least
/// recently used ready or failed entry. In-flight compiles are never dropped, so while more than `capacity`
/// compiles are in flight the count exceeds it until they finish. `remove(_:)` and `removeAll()` drop
/// entries explicitly. Dropping an entry releases only the cache's reference, so a pipeline a caller holds
/// keeps working. A failed entry stays failed until it is dropped; the next request after that compiles
/// again.
///
/// With a binary archive, every pipeline is created with the archive in `binaryArchives`. Under
/// `ArchiveMisses.compile` a miss compiles and adds the new functions to the archive, which the app writes
/// with `serializeArchive(to:)`; under `.fail` pipelines are created with `failOnBinaryArchiveMiss`, so
/// only archived code is used and a miss is a `.archiveMiss` failure. Library and pipeline compiles use
/// Metal's asynchronous calls and run concurrently; pipeline creation against an archive runs one at a time
/// on the archive's serial queue.
public final class PipelineCache: Sendable {
    public enum ArchiveMisses: Sendable {
        /// Compile on a miss and add the new functions to the archive.
        case compile
        /// Create pipelines with `MTLPipelineOption.failOnBinaryArchiveMiss`; a miss fails the entry.
        case fail
    }

    public static let defaultCapacity = 64

    public let device: any MTLDevice
    public let capacity: Int
    public let archiveMisses: ArchiveMisses
    private let state = Mutex(State())
    private let archive: ArchiveStore?

    /// Throws when `capacity` is less than one or the archive belongs to another device.
    public init(
        device: any MTLDevice, capacity: Int = PipelineCache.defaultCapacity,
        archive: sending (any MTLBinaryArchive)? = nil, archiveMisses: ArchiveMisses = .compile
    ) throws {
        guard capacity >= 1 else { throw ColorError("A pipeline cache holds at least one entry.") }
        if let archive {
            guard archive.device.registryID == device.registryID else {
                throw ColorError("The binary archive belongs to another device.")
            }
            self.archive = ArchiveStore(archive)
        } else {
            self.archive = nil
        }
        self.device = device
        self.capacity = capacity
        self.archiveMisses = archiveMisses
    }

    /// The current status without starting a compile.
    public func status(_ request: PipelineRequest) -> PipelineStatus {
        guard request.key.registryID == device.registryID else { return .failed(mismatch) }
        return state.withLock { $0.entries[request.key]?.status ?? .notStarted }
    }

    /// The pipeline when ready; otherwise `.compiling` or `.failed`, starting the compile when none has
    /// started. Never waits for a compile and never returns `.notStarted`.
    public func prepare(_ request: PipelineRequest) -> PipelineStatus {
        guard request.key.registryID == device.registryID else { return .failed(mismatch) }
        let (status, start) = state.withLock { state -> (PipelineStatus, Bool) in
            if let status = state.touch(request.key) { return (status, false) }
            state.begin(request.key, capacity: capacity)
            return (.compiling, true)
        }
        if start { compile(request) }
        return status
    }

    /// Waits for the pipeline, starting the compile when none has started. Throws the entry's
    /// `PipelineFailure`, or `CancellationError` when the waiting task is cancelled; cancelling a waiter
    /// does not stop the compile.
    public func pipeline(_ request: PipelineRequest) async throws -> any MTLComputePipelineState {
        guard request.key.registryID == device.registryID else { throw mismatch }
        let key = request.key
        let waiter = state.withLock { state in
            state.nextWaiter &+= 1
            return state.nextWaiter
        }
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                enum Next { case resume(Result<any MTLComputePipelineState, any Error>), wait, start }
                let next = state.withLock { state -> Next in
                    if Task.isCancelled { return .resume(.failure(CancellationError())) }
                    switch state.touch(key) {
                    case .ready(let pipeline): return .resume(.success(pipeline))
                    case .failed(let failure): return .resume(.failure(failure))
                    case .compiling:
                        state.entries[key]?.waiters[waiter] = continuation
                        return .wait
                    case .notStarted, nil:
                        state.begin(key, capacity: capacity)
                        state.entries[key]?.waiters[waiter] = continuation
                        return .start
                    }
                }
                switch next {
                case .resume(let result): continuation.resume(with: result)
                case .wait: break
                case .start: compile(request)
                }
            }
        } onCancel: {
            let continuation = state.withLock { $0.entries[key]?.waiters.removeValue(forKey: waiter) }
            continuation?.resume(throwing: CancellationError())
        }
    }

    /// Drops a ready or failed entry. Returns false when there is none or its compile is in flight.
    @discardableResult
    public func remove(_ key: PipelineKey) -> Bool {
        state.withLock { state in
            guard let entry = state.entries[key], !entry.isCompiling else { return false }
            state.entries[key] = nil
            return true
        }
    }

    /// Drops every ready and failed entry. In-flight compiles stay.
    public func removeAll() {
        state.withLock { state in state.entries = state.entries.filter { $0.value.isCompiling } }
    }

    /// The number of entries, in-flight compiles included.
    public var count: Int { state.withLock { $0.entries.count } }

    /// The last failure adding functions to the binary archive. The pipeline itself is still ready.
    public var lastArchiveFailure: PipelineFailure? { state.withLock { $0.lastArchiveFailure } }

    /// Writes the binary archive to `url`, waiting for pipeline creation already queued against it.
    /// Throws when the cache has no archive or Metal cannot write the file.
    public func serializeArchive(to url: URL) throws {
        guard let archive else { throw ColorError("The pipeline cache has no binary archive.") }
        try archive.queue.sync { try archive.withArchive { try $0.serialize(to: url) } }
    }

    /// The number of compiles the cache has started.
    package var compileCount: Int { state.withLock { $0.compiles } }

    private var mismatch: PipelineFailure {
        PipelineFailure(.deviceMismatch, diagnostic: "The request was made for another device.")
    }

    private func compile(_ request: PipelineRequest) {
        let key = request.key
        device.makeLibrary(source: request.source, options: request.options.makeCompileOptions()) {
            [self] library, error in
            guard let library else {
                let text = error.map { ($0 as NSError).localizedDescription } ?? "No library and no diagnostic."
                return finish(key, .failure(PipelineFailure(.library, diagnostic: text)))
            }
            guard let function = library.makeFunction(name: request.function) else {
                return finish(key, .failure(PipelineFailure(
                    .function, diagnostic: "The library has no function named \(request.function).")))
            }
            if let archive {
                archive.queue.async { [self] in
                    finish(key, archive.withArchive { makePipeline(function, archive: $0) })
                }
            } else {
                device.makeComputePipelineState(function: function) { [self] pipeline, error in
                    if let pipeline { return finish(key, .success(pipeline)) }
                    let text = error.map { ($0 as NSError).localizedDescription } ?? "No pipeline and no diagnostic."
                    finish(key, .failure(PipelineFailure(.pipeline, diagnostic: text)))
                }
            }
        }
    }

    /// Runs on the archive's queue.
    private func makePipeline(
        _ function: any MTLFunction, archive: any MTLBinaryArchive
    ) -> Result<any MTLComputePipelineState, PipelineFailure> {
        let descriptor = MTLComputePipelineDescriptor()
        descriptor.computeFunction = function
        descriptor.binaryArchives = [archive]
        let pipeline: any MTLComputePipelineState
        do {
            let options: MTLPipelineOption = archiveMisses == .fail ? .failOnBinaryArchiveMiss : []
            pipeline = try device.makeComputePipelineState(descriptor: descriptor, options: options, reflection: nil)
        } catch {
            let phase: PipelineFailure.Phase = archiveMisses == .fail ? .archiveMiss : .pipeline
            return .failure(PipelineFailure(phase, diagnostic: (error as NSError).localizedDescription))
        }
        if archiveMisses == .compile {
            do {
                try archive.addComputePipelineFunctions(descriptor: descriptor)
            } catch {
                let failure = PipelineFailure(.archiveAdd, diagnostic: (error as NSError).localizedDescription)
                state.withLock { $0.lastArchiveFailure = failure }
            }
        }
        return .success(pipeline)
    }

    private func finish(_ key: PipelineKey, _ result: Result<any MTLComputePipelineState, PipelineFailure>) {
        let waiters = state.withLock { state -> [CheckedContinuation<any MTLComputePipelineState, any Error>] in
            guard let entry = state.entries[key], entry.isCompiling else { return [] }
            state.tick &+= 1
            switch result {
            case .success(let pipeline): state.entries[key] = Entry(phase: .ready(pipeline), lastUse: state.tick)
            case .failure(let failure): state.entries[key] = Entry(phase: .failed(failure), lastUse: state.tick)
            }
            state.evict(capacity: capacity)
            return Array(entry.waiters.values)
        }
        for waiter in waiters {
            waiter.resume(with: result.mapError { $0 as any Error })
        }
    }
}

private struct Entry {
    enum Phase {
        case compiling
        case ready(any MTLComputePipelineState)
        case failed(PipelineFailure)
    }

    var phase: Phase
    var lastUse: UInt64
    var waiters = [UInt64: CheckedContinuation<any MTLComputePipelineState, any Error>]()

    var isCompiling: Bool {
        if case .compiling = phase { return true }
        return false
    }

    var status: PipelineStatus {
        switch phase {
        case .compiling: .compiling
        case .ready(let pipeline): .ready(pipeline)
        case .failed(let failure): .failed(failure)
        }
    }
}

private struct State {
    var entries = [PipelineKey: Entry]()
    var tick: UInt64 = 0
    var nextWaiter: UInt64 = 0
    var compiles = 0
    var lastArchiveFailure: PipelineFailure?

    /// The entry's status, marking a finished entry as just used; nil when there is no entry.
    mutating func touch(_ key: PipelineKey) -> PipelineStatus? {
        guard let entry = entries[key] else { return nil }
        if !entry.isCompiling {
            tick &+= 1
            entries[key]?.lastUse = tick
        }
        return entry.status
    }

    mutating func begin(_ key: PipelineKey, capacity: Int) {
        tick &+= 1
        compiles += 1
        entries[key] = Entry(phase: .compiling, lastUse: tick)
        evict(capacity: capacity)
    }

    /// Drops least recently used finished entries until at most `capacity` remain or only compiles are left.
    mutating func evict(capacity: Int) {
        while entries.count > capacity {
            guard let oldest = entries.filter({ !$0.value.isCompiling }).min(by: { $0.value.lastUse < $1.value.lastUse })
            else { return }
            entries[oldest.key] = nil
        }
    }
}

/// `MTLBinaryArchive` is not `Sendable`. The store reads `archive` only through `withArchive`, which must
/// run on `queue`, a serial queue, so no two threads use the archive at once.
private final class ArchiveStore: @unchecked Sendable {
    let queue = DispatchQueue(label: "PrismColor.PipelineCache.archive", qos: .userInitiated)
    private let archive: any MTLBinaryArchive

    init(_ archive: sending any MTLBinaryArchive) {
        self.archive = archive
    }

    func withArchive<Result>(_ body: (any MTLBinaryArchive) throws -> Result) rethrows -> Result {
        dispatchPrecondition(condition: .onQueue(queue))
        return try body(archive)
    }
}
