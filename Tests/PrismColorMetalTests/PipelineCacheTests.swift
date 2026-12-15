import Foundation
import Metal
import PrismColorCore
import PrismColorMetal
import Testing

/// A one-kernel source writing `value` to every element. `tag` makes the text unique, so a test's first
/// request is a miss in this cache and in Metal's own shader cache.
private func constantKernel(_ value: Float, tag: String = UUID().uuidString, name: String = "fill") -> String {
    """
    #include <metal_stdlib>
    using namespace metal;
    // \(tag)
    kernel void \(name)(device float* output [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        output[i] = \(value)f;
    }
    kernel void other(device float* output [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        output[i] = -\(value)f;
    }

    """
}

private func device() throws -> any MTLDevice { try #require(MTLCreateSystemDefaultDevice()) }

/// Runs a `constantKernel` pipeline over 16 elements and returns the output.
private func fill(_ pipeline: any MTLComputePipelineState, device: any MTLDevice) throws -> [Float] {
    let queue = try #require(device.makeCommandQueue())
    let output = try #require(device.makeBuffer(length: 16 * 4, options: .storageModeShared))
    let command = try #require(queue.makeCommandBuffer())
    let encoder = try #require(command.makeComputeCommandEncoder())
    encoder.setComputePipelineState(pipeline)
    encoder.setBuffer(output, offset: 0, index: 0)
    encoder.dispatchThreads(.init(width: 16, height: 1, depth: 1), threadsPerThreadgroup: .init(width: 16, height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    #expect(command.status == .completed)
    return Array(UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: Float.self), count: 16))
}

/// A sleeping poll can resume after the deadline even when the compiler has already finished.
private func settle(
    _ cache: PipelineCache, _ request: PipelineRequest, deadline: ContinuousClock.Instant = .now + .seconds(60),
    interval: Duration = .milliseconds(1), observe: (PipelineStatus, Duration) -> Void = { _, _ in }
) async throws -> PipelineStatus {
    while true {
        let before = ContinuousClock.now
        let status = cache.prepare(request)
        observe(status, ContinuousClock.now - before)
        guard case .compiling = status else { return status }
        guard ContinuousClock.now < deadline else {
            Issue.record("The compile was still pending at the deadline.")
            return status
        }
        try await Task.sleep(for: interval)
    }
}

@Test func missThenHitReturnsTheSamePipeline() async throws {
    let device = try device()
    let cache = try PipelineCache(device: device)
    let source = constantKernel(0.25)
    let request = try PipelineRequest(source: source, function: "fill", device: device)
    if case .notStarted = cache.status(request) {} else { Issue.record("A new cache has no entry.") }
    let first = try await cache.pipeline(request)
    let second = try await cache.pipeline(request)
    #expect(first === second)
    #expect(cache.prepare(request).pipeline === first)
    // Simulate a poll resuming late with a completed result in the cache.
    let late = try await settle(cache, request, deadline: .now)
    #expect(late.pipeline === first)
    #expect(cache.compileCount == 1 && cache.count == 1)
    #expect(try fill(first, device: device) == Array(repeating: 0.25, count: 16))

    // Source, function and every option are part of the key; each gives its own entry.
    let relaxed = VideoUniforms.compileOptions()
    relaxed.mathMode = .relaxed
    let preciseFunctions = VideoUniforms.compileOptions()
    preciseFunctions.mathFloatingPointFunctions = .precise
    let language = VideoUniforms.compileOptions()
    language.languageVersion = .version3_2
    let macro = VideoUniforms.compileOptions()
    macro.preprocessorMacros = ["PRISM_TEST": NSNumber(value: 1)]
    let variants = try [
        PipelineRequest(source: source + "\n", function: "fill", device: device),
        PipelineRequest(source: source, function: "other", device: device),
        PipelineRequest(source: source, function: "fill", options: relaxed, device: device),
        PipelineRequest(source: source, function: "fill", options: preciseFunctions, device: device),
        PipelineRequest(source: source, function: "fill", options: language, device: device),
        PipelineRequest(source: source, function: "fill", options: macro, device: device),
        PipelineRequest(source: source, function: "fill", options: MTLCompileOptions(), device: device),
    ]
    #expect(Set(variants.map(\.key) + [request.key]).count == variants.count + 1)
    var pipelines = [first]
    for variant in variants {
        pipelines.append(try await cache.pipeline(variant))
    }
    #expect(Set(pipelines.map(ObjectIdentifier.init)).count == pipelines.count)
    #expect(cache.compileCount == variants.count + 1 && cache.count == variants.count + 1)
    #expect(try fill(pipelines[2], device: device) == Array(repeating: -0.25, count: 16))

    // The device is part of the key.
    let options = try PipelineCompileOptions(VideoUniforms.compileOptions())
    let here = PipelineKey(source: source, function: "fill", options: options, registryID: device.registryID)
    let there = PipelineKey(source: source, function: "fill", options: options, registryID: device.registryID &+ 1)
    #expect(here == request.key && here != there)
    let others = MTLCopyAllDevices().filter { $0.registryID != device.registryID }
    if let other = others.first {
        let foreign = try PipelineRequest(source: source, function: "fill", device: other)
        #expect(foreign.key != request.key)
        if case .failed(let failure) = cache.prepare(foreign) {
            #expect(failure.phase == .deviceMismatch)
        } else {
            Issue.record("A request for another device fails.")
        }
        let otherCache = try PipelineCache(device: other)
        #expect(try await otherCache.pipeline(foreign) !== first)
    }
}

/// The key text and digest for fixed options and device ID are frozen: changing how keys are formed is a
/// visible change for apps that persist or log keys. Both digests were computed outside Swift from the byte
/// format `PipelineKey` documents, so the fixture checks the documentation as well as the code.
@Test func keyDerivationIsFrozen() throws {
    // Every codegen option is set explicitly, so the fixture does not follow the video defaults.
    let options = VideoUniforms.compileOptions()
    options.mathMode = .safe
    options.mathFloatingPointFunctions = .precise
    options.languageVersion = .version4_0
    options.preprocessorMacros = ["B": "two" as NSString, "A": NSNumber(value: 1)]
    let snapshot = try PipelineCompileOptions(options)
    let key = PipelineKey(source: "kernel void k() {}", function: "k", options: snapshot, registryID: 0x1234_5678)
    let common = """
        languageVersion=262144
        mathMode=0
        mathFloatingPointFunctions=1
        preserveInvariance=false
        optimizationLevel=0
        compileSymbolVisibility=0
        allowReferencingUndefinedSymbols=false
        maxTotalThreadsPerThreadgroup=0
        requiredThreadsPerThreadgroup=0,0,0
        enableLogging=false
        """
    var hasRoundingMode = false
    #if compiler(>=6.4)  // Xcode 27, whose SDK declares the property.
    if #available(macOS 27, *) { hasRoundingMode = true }
    #endif
    if hasRoundingMode {
        #expect(snapshot.keyText == common + "\nfloatingPointConversionRoundingMode=0\nmacro A=number:q:1\nmacro B=string:two")
        #expect(key.description == "7b769b7e4a611cb0e2ee382f870d3f634c9a2a9a989d684d0d3ff07a632fb579")
    } else {
        #expect(snapshot.keyText == common + "\nfloatingPointConversionRoundingMode=absent\nmacro A=number:q:1\nmacro B=string:two")
        #expect(key.description == "31f5c817cd21710838b696ce9acdbeff24743f94d585060d5de98d6bb8732165")
    }
    // Rebuilt options hold the snapshot exactly.
    let rebuilt = try PipelineCompileOptions(snapshot.makeCompileOptions())
    #expect(rebuilt.keyText == snapshot.keyText)
}

@Test func concurrentRequestsCompileOnce() async throws {
    let device = try device()
    let cache = try PipelineCache(device: device)
    let request = try PipelineRequest(source: constantKernel(0.5), function: "fill", device: device)
    let pipelines = try await withThrowingTaskGroup(of: ObjectIdentifier.self) { group in
        for _ in 0..<32 {
            group.addTask { ObjectIdentifier(try await cache.pipeline(request)) }
        }
        return try await group.reduce(into: Set<ObjectIdentifier>()) { $0.insert($1) }
    }
    #expect(pipelines.count == 1 && cache.compileCount == 1)

    // Render threads polling at once also start one compile.
    let polled = try PipelineRequest(source: constantKernel(0.75), function: "fill", device: device)
    DispatchQueue.concurrentPerform(iterations: 32) { _ in _ = cache.prepare(polled) }
    let status = try await settle(cache, polled)
    #expect(status.pipeline != nil && cache.compileCount == 2)
}

/// How long a blocking library and pipeline compile of `source` takes.
private func synchronousCompile(_ source: String, device: any MTLDevice) throws -> Duration {
    let started = ContinuousClock.now
    let library = try device.makeLibrary(source: source, options: VideoUniforms.compileOptions())
    _ = try device.makeComputePipelineState(function: try #require(library.makeFunction(name: "fill")))
    return ContinuousClock.now - started
}

/// `prepare` reports compiling, then ready, and returns without waiting for the compile.
@Test func prepareNeverWaits() async throws {
    let device = try device()
    let cache = try PipelineCache(device: device)
    // A synchronous compile of a fresh source of the same shape, for scale.
    let synchronous = try synchronousCompile(constantKernel(1), device: device)

    let request = try PipelineRequest(source: constantKernel(2), function: "fill", device: device)
    var calls = [Duration]()
    var sawCompiling = false
    let result = try await settle(cache, request, interval: .microseconds(200)) { status, elapsed in
        calls.append(elapsed)
        if case .compiling = status { sawCompiling = true }
    }
    let pipeline = try #require(result.pipeline)
    #expect(sawCompiling)
    #expect(try fill(pipeline, device: device) == Array(repeating: 2, count: 16))
    // The first call starts the compile; every call only takes the lock and hashes nothing. Measured on an
    // Apple silicon Mac across runs: typical calls take tens of microseconds and the slowest 29–58 µs alone,
    // against 43–270 ms for the synchronous compile. The median stays under a millisecond. The slowest call may
    // be preempted on a loaded machine running other GPU suites in parallel, so it is held to a quarter of the
    // synchronous compile (at least 5 ms): a call that waited for the compile cannot pass either bound.
    let slowest = try #require(calls.max())
    let median = calls.sorted()[calls.count / 2]
    print("prepareNeverWaits: \(calls.count) calls, median \(median), slowest \(slowest), synchronous compile \(synchronous)")
    #expect(median < .milliseconds(1))
    #expect(slowest < max(.milliseconds(5), synchronous / 4))
}

@Test func brokenSourceFailsWithDiagnostic() async throws {
    let device = try device()
    let cache = try PipelineCache(device: device)
    let broken = try PipelineRequest(
        source: "#include <metal_stdlib>\nkernel void fill(device float* o [[buffer(0)]]) { o[0] = undefinedName; }\n",
        function: "fill", device: device)
    guard case .failed(let failure) = try await settle(cache, broken) else {
        Issue.record("Broken MSL fails.")
        return
    }
    #expect(failure.phase == .library && failure.diagnostic.contains("undefinedName"))
    let late = try await settle(cache, broken, deadline: .now)
    guard case .failed(let cached) = late else { Issue.record("Missing cached failure."); return }
    #expect(cached == failure)
    await #expect(throws: failure) { try await cache.pipeline(broken) }
    // A failure stays cached: asking again starts no compile.
    _ = cache.prepare(broken)
    #expect(cache.compileCount == 1)
    // Removing the entry is how a caller retries.
    #expect(cache.remove(broken.key))
    if case .notStarted = cache.status(broken) {} else { Issue.record("A removed entry is gone.") }
    _ = try await settle(cache, broken)
    #expect(cache.compileCount == 2)

    let missing = try PipelineRequest(source: constantKernel(3), function: "absent", device: device)
    await #expect(throws: PipelineFailure.self) { try await cache.pipeline(missing) }
    if case .failed(let failure) = cache.status(missing) { #expect(failure.phase == .function) }
}

@Test func evictionDropsOnlyTheCachesReference() async throws {
    let device = try device()
    let cache = try PipelineCache(device: device, capacity: 2)
    let requests = try [4, 5, 6].map { try PipelineRequest(source: constantKernel(Float($0)), function: "fill", device: device) }
    let a = try await cache.pipeline(requests[0])
    let b = try await cache.pipeline(requests[1])
    #expect(cache.prepare(requests[0]).pipeline === a)  // a is now the most recently used
    _ = try await cache.pipeline(requests[2])
    #expect(cache.count == 2)
    if case .notStarted = cache.status(requests[1]) {} else { Issue.record("The least recently used entry is dropped.") }
    #expect(cache.status(requests[0]).pipeline === a)
    // The caller's reference to the dropped pipeline still works.
    #expect(try fill(b, device: device) == Array(repeating: 5, count: 16))

    cache.removeAll()
    #expect(cache.count == 0)
    #expect(!cache.remove(requests[0].key))

    // An in-flight compile is never dropped.
    let pending = try PipelineRequest(source: constantKernel(7), function: "fill", device: device)
    if case .compiling = cache.prepare(pending) {
        #expect(!cache.remove(pending.key))
        cache.removeAll()
        #expect(cache.count == 1)
    }
    _ = try await cache.pipeline(pending)
}

@Test func cancellingAWaiterKeepsTheCompile() async throws {
    let device = try device()
    let cache = try PipelineCache(device: device)
    let request = try PipelineRequest(source: constantKernel(8), function: "fill", device: device)
    let waiter = Task { try await cache.pipeline(request) }
    waiter.cancel()
    // The compile takes milliseconds, so the cancelled waiter returns before it; either way it never hangs.
    if case .failure(let error) = await waiter.result { #expect(error is CancellationError) }
    let status = try await settle(cache, request)
    #expect(status.pipeline != nil && cache.compileCount == 1)
}

@Test func invalidConfigurationsThrow() throws {
    let device = try device()
    #expect(throws: ColorError.self) { try PipelineCache(device: device, capacity: 0) }
    #expect(throws: ColorError.self) { try PipelineRequest(source: "", function: "fill", device: device) }
    #expect(throws: ColorError.self) { try PipelineRequest(source: constantKernel(1), function: "", device: device) }
    let dynamic = VideoUniforms.compileOptions()
    dynamic.libraryType = .dynamic
    #expect(throws: ColorError.self) { try PipelineRequest(source: constantKernel(1), function: "fill", options: dynamic, device: device) }
    let cache = try PipelineCache(device: device)
    #expect(throws: ColorError.self) {
        try cache.serializeArchive(to: FileManager.default.temporaryDirectory.appending(path: "unused.metallib"))
    }
}

/// An archive filled by one cache and written to disk lets a fresh cache create the same pipeline with
/// `failOnBinaryArchiveMiss`, and an empty archive does not.
@Test func binaryArchiveRoundTrip() async throws {
    let device = try device()
    let program = try MetalProgram(TransformPlan(inputs: 3, stages: [
        .transfer(channel: 0, function: .log(.sLog3), encoding: true),
        .transfer(channel: 1, function: .log(.sLog3), encoding: false),
    ]))
    // A unique comment keeps the source out of any earlier run's caches.
    let source = program.source + "// \(UUID().uuidString)\n"
    let request = try PipelineRequest(source: source, function: PipelineRequest.programFunction, device: device)
    let url = FileManager.default.temporaryDirectory.appending(path: "PipelineCacheTests-\(UUID().uuidString).metallib")
    defer { try? FileManager.default.removeItem(at: url) }

    let writer = try PipelineCache(device: device, archive: try device.makeBinaryArchive(descriptor: MTLBinaryArchiveDescriptor()))
    _ = try await writer.pipeline(request)
    #expect(writer.lastArchiveFailure == nil)
    try writer.serializeArchive(to: url)
    #expect(FileManager.default.fileExists(atPath: url.path))

    let descriptor = MTLBinaryArchiveDescriptor()
    descriptor.url = url
    let reader = try PipelineCache(device: device, archive: try device.makeBinaryArchive(descriptor: descriptor), archiveMisses: .fail)
    let pipeline = try await reader.pipeline(request)
    #expect(reader.compileCount == 1)

    let empty = try PipelineCache(device: device, archive: try device.makeBinaryArchive(descriptor: MTLBinaryArchiveDescriptor()), archiveMisses: .fail)
    guard case .failed(let failure) = try await settle(empty, request) else {
        Issue.record("An empty archive misses under failOnBinaryArchiveMiss.")
        return
    }
    #expect(failure.phase == .archiveMiss)

    // The archived pipeline runs the plan.
    let resources = try MetalResources(program, device: device, options: VideoUniforms.compileOptions())
    let input = (0..<64).map { SIMD4<Float>(Float($0) / 63, Float($0) / 63, 0, 1) }
    #expect(try convert(input, pipeline: pipeline, resources: resources, device: device)
            == convert(input, pipeline: resources.samples, resources: resources, device: device))
}

private func convert(
    _ input: [SIMD4<Float>], pipeline: any MTLComputePipelineState, resources: MetalResources, device: any MTLDevice
) throws -> [SIMD4<Float>] {
    let queue = try #require(device.makeCommandQueue())
    let buffer = try #require(device.makeBuffer(bytes: input, length: input.count * 16, options: .storageModeShared))
    let output = try #require(device.makeBuffer(length: input.count * 16, options: .storageModeShared))
    let command = try #require(queue.makeCommandBuffer())
    let encoder = try #require(command.makeComputeCommandEncoder())
    encoder.setComputePipelineState(pipeline)
    encoder.setBuffer(buffer, offset: 0, index: 1)
    encoder.setBuffer(output, offset: 0, index: 2)
    resources.bindTables(to: encoder)
    encoder.dispatchThreads(.init(width: input.count, height: 1, depth: 1), threadsPerThreadgroup: .init(width: 64, height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    #expect(command.status == .completed)
    return Array(UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: SIMD4<Float>.self), count: input.count))
}

/// A cached S-Log3 plan pipeline gives the same bits as `MetalResources` compiled with the video options.
/// Budget: zero, bit for bit. Both compile the same source with the same options on the same device, so any
/// difference would mean the cache compiled something else.
@Test func cachedPlanMatchesMetalResourcesBitForBit() async throws {
    let device = try device()
    let plan = try TransformPlan(inputs: 3, stages: [
        .transfer(channel: 0, function: .log(.sLog3), encoding: true),
        .transfer(channel: 1, function: .log(.sLog3), encoding: false),
        .transfer(channel: 2, function: .log(.sLog3), encoding: true),
    ])
    let program = try MetalProgram(plan)
    let resources = try MetalResources(program, device: device, options: VideoUniforms.compileOptions())
    let cache = try PipelineCache(device: device)
    let pipeline = try await cache.pipeline(PipelineRequest(program, device: device))
    // Scene-linear from below black to well above diffuse white on the encoded lanes, code values from
    // below 0 to above 1 on the decoded lane, and the special values safe math keeps.
    var input = (0..<4096).map { i -> SIMD4<Float> in
        let t = Float(i) / 4095
        return SIMD4(-0.05 + t * 40, -0.1 + t * 1.2, t * t * 10, t)
    }
    input += [SIMD4(.infinity, .nan, -.infinity, 0), SIMD4(Float.leastNonzeroMagnitude, -0, 0, 1)]
    let cached = try convert(input, pipeline: pipeline, resources: resources, device: device)
    let reference = try convert(input, pipeline: resources.samples, resources: resources, device: device)
    let bits = { (v: [SIMD4<Float>]) in v.flatMap { s in (0..<4).map { s[$0].bitPattern } } }
    #expect(bits(cached) == bits(reference))
}
