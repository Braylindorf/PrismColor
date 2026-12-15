import PrismColorCore

extension VideoMath {
    /// Use VideoUniforms.compileOptions() to preserve NaN inputs to sampled curves with v2.
    public func metalProgram(_ plan: TransformPlan) throws -> MetalProgram {
        try MetalProgram(plan, math: self)
    }

    public func metalStageEmitter() -> MetalStageEmitter {
        MetalStageEmitter(math: self)
    }

    /// Use the same selection for plan construction, fused rendering and the fallback.
    public func fusedKernel(descriptor: VideoSourceDescriptor, plan: TransformPlan, alpha: AlphaPolicy,
                            matte: VideoMatteOutput = .sourceAlpha) throws -> FusedVideoKernel {
        try FusedVideoKernel(descriptor: descriptor, plan: plan, alpha: alpha, matte: matte, math: self)
    }

    public func supportsUber(_ source: VideoSourceDescriptor, plan: TransformPlan, alpha: AlphaPolicy = .straight,
                             matte: VideoMatteOutput = .sourceAlpha) -> Bool {
        (try? encodeUber(source: source, plan: plan, alpha: alpha, matte: matte)) != nil
    }

    public func encodeUber(source: VideoSourceDescriptor, plan: TransformPlan, alpha: AlphaPolicy = .straight,
                           matte: VideoMatteOutput = .sourceAlpha) throws -> UberKernel.Plan {
        try UberKernel.encodePlan(source: source, plan: plan, alpha: alpha, matte: matte, math: self)
    }
}
