import Foundation
import simd

extension ICCConversion {
    /// Reference display value before destination TRC clipping and encoding.
    public func linearRGB(_ sample: SIMD4<Double>) throws -> XYZ {
        guard case .matrix(let matrix, _) = output else { throw ColorError("Expected matrix RGB destination.") }
        if paperWhite != nil && sample == .zero { return .one }
        let sourceXYZ: XYZ
        switch input {
        case .matrix(let m, let curves):
            var linear = sample.xyz
            for c in 0..<3 where !curves[c].isLinearDisplayCurve {
                linear[c] = curves[c].apply(linear[c], inverse: false)
            }
            sourceXYZ = m * linear
        case .gray(let curve, let lab) where curve.isLinearDisplayCurve:
            sourceXYZ = lab ? Colorimetry.xyz([100 * sample.x, 0, 0]) : Colorimetry.d50 * sample.x
        default: sourceXYZ = input.toXYZ(sample)
        }
        let xyz = sourceXYZ * scale + offset
        return matrix * (boundXYZ ? simd_max(.zero, xyz) : xyz)
    }

    /// The selected ICC stages ending in the destination's unbounded linear RGB primaries.
    public func linearRGBPlan() throws -> TransformPlan {
        guard case .matrix(let destination, _) = output else { throw ColorError("Expected matrix RGB destination.") }
        var (inputs, stages) = try sourceStages(display: true)
        stages.append(.iccScale(scale, offset: offset))
        if boundXYZ { stages.append(.clampNegative) }
        stages.append(.iccMatrix(destination))
        if paperWhite != nil { stages.append(.paperWhite) }
        return try TransformPlan(inputs: inputs, stages: stages)
    }
    private func sourceStages(display: Bool) throws -> (Int, [TransformStage]) {
        var stages = [TransformStage]()
        let inputs: Int
        switch input {
        case .labPCS:
            inputs = 3
            stages.append(.labToXYZ)
        case .matrix(let m, let curves):
            inputs = 3
            for (channel, curve) in curves.enumerated() {
                if !display && !connectsLab { stages.append(.clampUnit(channel: channel)) }
                try curve.appendDecode(channel, to: &stages)
            }
            stages.append(.iccMatrix(m))
        case .gray(let curve, let lab):
            inputs = 1
            if !display && !connectsLab { stages.append(.clampUnit(channel: 0)) }
            try curve.appendDecode(0, to: &stages)
            stages.append(.channels([0, 0, 0]))
            if lab {
                stages.append(.iccScale([100, 0, 0]))
                stages.append(.labToXYZ)
            } else {
                stages.append(.iccScale(Colorimetry.d50))
            }
        case .multi(let table, let lab):
            inputs = table.inputs
            stages += try table.planStages()
            if lab {
                stages.append(.iccScale([100, 255, 255], offset: [0, -128, -128]))
                stages.append(.labToXYZ)
            } else {
                stages.append(.iccScale(XYZ(repeating: 65535.0 / 32768)))
            }
        case .lookup(let table, let lab, _):
            inputs = table.inputs
            stages += try table.displayStages()
            if lab {
                let k = table.wide ? 65535.0 / 65280 : 1
                // Clamp only L*: a lut16 may encode values above legacy PCS white.
                stages.append(.iccScale([k, 255 * k, 255 * k], offset: [0, -128, -128]))
                stages.append(.sampled(channel: 0, samples: [0, 100]))
                stages.append(.labToXYZ)
            } else {
                stages.append(.iccScale(XYZ(repeating: 65535.0 / 32768)))
            }
        }
        return (inputs, stages)
    }

    /// Compiles both bounded device legs, including the destination's stored B-to-A sequence.
    public func devicePlan() throws -> TransformPlan {
        var (inputs, stages) = try sourceStages(display: false)
        stages.append(.iccScale(scale, offset: offset))
        if boundXYZ { stages.append(.clampNegative) }

        func encodePCS(lab: Bool, wide: Bool, chroma: Double) {
            if lab {
                stages.append(.xyzToLab)
                stages.append(.iccScale([0.01, 1/chroma, 1/chroma], offset: [0, 128/chroma, 128/chroma]))
                stages.append(.clampUnit(channel: 0))
                if wide { stages.append(.iccScale(XYZ(repeating: 65280.0 / 65535))) }
            } else {
                stages.append(.iccScale(XYZ(repeating: 32768.0 / 65535)))
            }
        }
        switch output {
        case .labPCS: stages.append(.xyzToLab)
        case .multi(let table, let lab):
            encodePCS(lab: lab, wide: false, chroma: 255)
            stages += try table.planStages()
        case .lookup(let table, let lab, let policy):
            encodePCS(lab: lab, wide: table.wide, chroma: !table.wide && policy == .prismV1 ? 256 : 255)
            stages += try table.displayStages()
        case .matrix(let matrix, let curves):
            stages.append(.iccMatrix(matrix))
            for (c, curve) in curves.enumerated() where !connectsLab || !curve.isLinearDisplayCurve {
                stages.append(.inverseCurve(channel: c, curve: curve))
            }
        case .gray(let curve, let lab):
            if lab {
                stages.append(.xyzToLab)
                stages.append(.iccScale([0.01, 1, 1]))
            }
            stages.append(.channels([lab ? 0 : 1]))
            if !connectsLab || !curve.isLinearDisplayCurve {
                stages.append(.inverseCurve(channel: 0, curve: curve))
            }
        }
        if zeroInkChannels > 0 { stages.append(.zeroInk(channels: zeroInkChannels)) }
        if paperWhite != nil { stages.append(.paperWhite) }
        return try TransformPlan(inputs: inputs, stages: stages)
    }

}

extension TransformStage {
    fileprivate static func iccScale(_ scale: XYZ, offset: XYZ = .zero) -> Self {
        iccMatrix(simd_double3x3(diagonal: scale), offset: offset)
    }

    fileprivate static func iccMatrix(_ m: simd_double3x3, offset: XYZ = .zero) -> Self {
        func row(_ i: Int) -> SIMD4<Float> { SIMD4(Float(m[0][i]), Float(m[1][i]), Float(m[2][i]), Float(offset[i])) }
        return .matrix(row(0), row(1), row(2))
    }
}

extension ToneCurve {
    var isLinearDisplayCurve: Bool {
        switch self {
        case .identity, .gamma(1): true
        case .parametric(let p): p.type == 0 && p.parameters[0] == 1
        default: false
        }
    }

    func appendDecode(_ channel: Int, to stages: inout [TransformStage]) throws {
        if isLinearDisplayCurve { return }
        stages.append(.clampUnit(channel: channel))
        switch self {
        case .identity: break
        case .gamma(let g): stages.append(.transfer(channel: channel, function: .gamma(g), encoding: false))
        case .sampled(let values):
            guard values.count <= 65536 else { throw ColorError("Display curve exceeds Metal limit.") }
            stages.append(.sampled(channel: channel, samples: values.map { Float($0) / 65535 }))
        case .parametric(let curve): stages.append(.parametric(channel: channel, curve: curve, signedReflection: false))
        }
    }
}

extension ICCLookup {
    fileprivate func displayStages() throws -> [TransformStage] {
        let entries = outputStart - gridStart
        guard entries <= 16 * 1024 * 1024 else { throw ColorError("Display CLUT exceeds Metal limit.") }
        var stages = [TransformStage]()
        if let matrix { stages.append(.iccMatrix(matrix)) }
        func appendCurves(start: Int, count: Int, channels: Int) {
            for c in 0..<channels {
                let base = start + c * count
                stages.append(.sampled(channel: c, samples: (0..<count).map { Float(value(base + $0)) }))
            }
        }
        appendCurves(start: 0, count: inputCount, channels: inputs)
        var data = Data(count: entries * 2)
        data.withUnsafeMutableBytes { bytes in
            for i in 0..<entries { bytes.storeBytes(of: word(gridStart + i), toByteOffset: i * 2, as: UInt16.self) }
        }
        stages.append(
            .preciseLookup(try LookupTable(grid: Array(repeating: grid, count: inputs), outputs: outputs, data: data)))
        appendCurves(start: outputStart, count: outputCount, channels: outputs)
        return stages
    }
}

extension ICCMultiFunction {
    func planStages() throws -> [TransformStage] {
        var plan = [TransformStage]()
        for stage in stages {
            switch stage {
            case .curves(let curves):
                for (c, curve) in curves.enumerated() {
                    try curve.appendDecode(c, to: &plan)
                    plan.append(.clampUnit(channel: c))
                }
            case .matrix(let matrix, let offset):
                plan.append(.iccMatrix(matrix, offset: offset))
                for c in 0..<3 { plan.append(.clampUnit(channel: c)) }
            case .clut(let grid):
                let entries = grid.nodes * grid.outputs
                guard entries <= 16 * 1024 * 1024 else { throw ColorError("Display CLUT exceeds Metal limit.") }
                var data = Data(count: entries * 2)
                data.withUnsafeMutableBytes { bytes in
                    for i in 0..<entries { bytes.storeBytes(of: grid.word(i), toByteOffset: 2 * i, as: UInt16.self) }
                }
                plan.append(.preciseLookup(try LookupTable(grid: grid.dimensions, outputs: grid.outputs, data: data)))
            }
        }
        return plan
    }
}
