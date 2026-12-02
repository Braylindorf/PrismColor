@preconcurrency import ColorSync
import Foundation
import PrismColorCore
import Synchronization

extension ColorConversion {
    /// Converts native-endian packed, straight channels into disjoint caller-owned storage.
    /// Both buffers must be aligned for their precision. The destination may have spare capacity.
    public func convert(
        _ input: UnsafeRawBufferPointer, layout: SampleLayout,
        into output: UnsafeMutableRawBufferPointer,
        precision: SampleLayout.Precision
    ) throws {
        try convertPacked(input, layout: layout, into: output, precision: precision)
    }

    func convertPacked(
        _ input: UnsafeRawBufferPointer, layout: SampleLayout,
        into output: UnsafeMutableRawBufferPointer, precision: SampleLayout.Precision,
        inputLab: LabIntegerCodec? = nil, outputLab: LabIntegerCodec? = nil
    ) throws {
        let ins = inputChannels
        let outs = outputChannels
        let inputStride = layout.precision.bytes * ins
        let outputStride = precision.bytes * outs
        guard layout.channels == ins, layout.range == 0...1, input.count.isMultiple(of: inputStride)
        else {
            throw ColorError("Invalid packed input.", reason: .invalidSamples)
        }
        let count = input.count / inputStride
        guard count <= output.count / outputStride else {
            throw ColorError("Output buffer is too small.", reason: .insufficientOutputCapacity)
        }
        guard count > 0 else { return }
        let src = UInt(bitPattern: input.baseAddress)
        let dst = UInt(bitPattern: output.baseAddress)
        guard src != 0, dst != 0, src.isMultiple(of: UInt(layout.precision.bytes)),
            dst.isMultiple(of: UInt(precision.bytes)),
            dst >= src ? dst - src >= UInt(input.count) : src - dst >= UInt(count * outputStride)
        else { throw ColorError("Expected aligned, disjoint packed buffers.", reason: .invalidSamples) }

        let chunks = 1 + (count - 1) / Self.chunk
        let workers = min(8, chunks)
        let failed = Atomic<Bool>(false)
        let next = Atomic<Int>(0)
        @Sendable func process() throws {
            guard let source = UnsafeRawPointer(bitPattern: src),
                let destination = UnsafeMutableRawPointer(bitPattern: dst)
            else { return }
            while true {
                let chunk = next.wrappingAdd(1, ordering: .relaxed).oldValue
                guard chunk < chunks else { return }
                let i = chunk * Self.chunk
                let n = min(Self.chunk, count - i)
                let a = source + i * inputStride
                let b = destination + i * outputStride
                if let batch = ownedBatch {
                    Self.runOwned(batch, n, a, ins, layout.precision, b, outs, precision,
                                  inputLab: inputLab, outputLab: outputLab)
                } else if connectsLab {
                    try runPlatformLab(n, a, layout.precision, b, precision, inputLab: inputLab, outputLab: outputLab)
                } else {
                    func run(_ p: UnsafeMutablePointer<Float>) throws {
                        switch layout.precision {
                        case .uInt8:
                            try convertChunk(
                                0, a.assumingMemoryBound(to: UInt8.self), p, n, kColorSync8BitInteger)
                        case .uInt16:
                            try convertChunk(
                                0, a.assumingMemoryBound(to: UInt16.self), p, n, kColorSync16BitInteger)
                        case .float32:
                            try convertChunk(0, a.assumingMemoryBound(to: Float.self), p, n, kColorSync32BitFloat)
                        }
                    }
                    if precision == .float32 {
                        try run(b.assumingMemoryBound(to: Float.self))
                    } else {
                        try withUnsafeTemporaryAllocation(of: Float.self, capacity: n * outs) { temp in
                            guard let address = temp.baseAddress else { return }
                            try run(address)
                            if precision == .uInt8 {
                                for j in temp.indices {
                                    b.assumingMemoryBound(to: UInt8.self)[j] = Self.code(Double(temp[j]))
                                }
                            } else {
                                for j in temp.indices {
                                    b.assumingMemoryBound(to: UInt16.self)[j] = Self.code(Double(temp[j]))
                                }
                            }
                        }
                    }
                }
            }
        }
        if workers == 1 {
            try process()
            return
        }
        DispatchQueue.concurrentPerform(iterations: workers) { _ in
            do { try process() } catch { failed.store(true, ordering: .relaxed) }
        }
        if failed.load(ordering: .relaxed) { throw ColorError("Packed color conversion failed.", reason: .conversionFailed) }
    }

    static func runOwned(
        _ batch: ICCBatch, _ count: Int, _ src: UnsafeRawPointer,
        _ ins: Int, _ inputPrecision: SampleLayout.Precision,
        _ dst: UnsafeMutableRawPointer, _ outs: Int, _ outputPrecision: SampleLayout.Precision,
        inputLab: LabIntegerCodec? = nil, outputLab: LabIntegerCodec? = nil
    ) {
        withUnsafeTemporaryAllocation(of: SIMD4<Double>.self, capacity: min(256, count)) { temp in
            for start in stride(from: 0, to: count, by: temp.count) {
                let block = UnsafeMutableBufferPointer(
                    rebasing: temp.prefix(min(temp.count, count - start)))
                func unpack(_ read: (Int) -> Double) {
                    for i in block.indices {
                        let j = (start + i) * ins
                        switch ins {
                        case 1: block[i] = [read(j), 0, 0, 0]
                        case 3: block[i] = [read(j), read(j + 1), read(j + 2), 0]
                        default: block[i] = [read(j), read(j + 1), read(j + 2), read(j + 3)]
                        }
                    }
                }
                if let inputLab {
                    let read = labCodeReader(src, precision: inputPrecision)
                    for i in block.indices { block[i] = SIMD4(inputLab.decode(read((start + i) * 3)), 0) }
                    batch.apply(block)
                } else {
                    switch inputPrecision {
                    case .uInt8:
                        batch.applyInteger(
                            src.assumingMemoryBound(to: UInt8.self) + start * ins, channels: ins, block: block)
                    case .uInt16:
                        batch.applyInteger(
                            src.assumingMemoryBound(to: UInt16.self) + start * ins, channels: ins, block: block)
                    case .float32:
                        unpack { Double(src.assumingMemoryBound(to: Float.self)[$0]) }
                        batch.apply(block)
                    }
                }
                func pack(_ write: (Int, Double) -> Void) {
                    for i in block.indices {
                        let j = (start + i) * outs
                        let v = block[i]
                        write(j, v.x)
                        if outs >= 3 {
                            write(j + 1, v.y)
                            write(j + 2, v.z)
                            if outs == 4 { write(j + 3, v.w) }
                        }
                    }
                }
                if let outputLab {
                    let write = labCodeWriter(dst, precision: outputPrecision)
                    for i in block.indices { write((start + i) * 3, outputLab.encode(Lab(block[i].x, block[i].y, block[i].z))) }
                    continue
                }
                switch outputPrecision {
                case .uInt8: pack { dst.assumingMemoryBound(to: UInt8.self)[$0] = code($1) }
                case .uInt16: pack { dst.assumingMemoryBound(to: UInt16.self)[$0] = code($1) }
                case .float32: pack { dst.assumingMemoryBound(to: Float.self)[$0] = Float($1) }
                }
            }
        }
    }

}

extension SampleLayout.Precision {
    fileprivate var bytes: Int {
        switch self {
        case .uInt8: 1
        case .uInt16: 2
        case .float32: 4
        }
    }
}
