/// Packed integer codes for D50 Lab. Each tuple is L*, a*, b*. Resolve byte order and planes
/// before decoding. Alpha is separate.
public enum LabEncoding: Sendable, CaseIterable {
    /// TIFF photometric 8. Chroma is signed two's-complement, with eight fractional bits in UInt16.
    case tiffCIELab
    /// TIFF photometric 9 and legacy ICC PCS Lab. UInt16 white is 0xff00.
    case tiffICCLab
    /// ICC v4 full-range PCS Lab. UInt16 chroma spans −128 to +127.
    case iccPCS
    /// PSD/PSB Lab image channels. UInt16 white is 0xffff and chroma spans −128 to +128.
    case psd

    /// Interprets three UInt8 codes in this encoding.
    public func decode(_ codes: SIMD3<UInt8>) -> Lab { codec(wide: false).decode(SIMD3<Double>(codes)) }
    /// Interprets three host-endian UInt16 codes in this encoding.
    public func decode(_ codes: SIMD3<UInt16>) -> Lab { codec(wide: true).decode(SIMD3<Double>(codes)) }

    /// Bounds and rounds Lab to the nearest representable UInt8 codes.
    public func encode8(_ lab: Lab) -> SIMD3<UInt8> {
        SIMD3<UInt8>(codec(wide: false).encode(lab))
    }

    /// Bounds and rounds Lab to the nearest representable host-endian UInt16 codes.
    public func encode16(_ lab: Lab) -> SIMD3<UInt16> {
        SIMD3<UInt16>(codec(wide: true).encode(lab))
    }

    package func codec(wide: Bool) -> LabIntegerCodec {
        let maxCode = wide ? 65535.0 : 255.0
        let midpoint = wide ? 32768.0 : 128.0
        let fractionalScale = wide ? 256.0 : 1.0
        switch self {
        case .tiffCIELab:
            return .init(lightMax: maxCode, chromaScale: fractionalScale, bias: 0,
                         maxCode: maxCode, signedBoundary: midpoint)
        case .tiffICCLab:
            return .init(lightMax: wide ? 65280 : 255, chromaScale: fractionalScale, bias: midpoint,
                         maxCode: maxCode, signedBoundary: 0)
        case .iccPCS:
            return .init(lightMax: maxCode, chromaScale: maxCode / 255, bias: 128 * (maxCode / 255),
                         maxCode: maxCode, signedBoundary: 0)
        case .psd:
            let scale = maxCode / (wide ? 256 : 255)
            return .init(lightMax: maxCode, chromaScale: scale, bias: 128 * scale,
                         maxCode: maxCode, signedBoundary: 0)
        }
    }
}

package struct LabIntegerCodec: Sendable {
    let lightMax, chromaScale, bias, maxCode, signedBoundary: Double

    package func decode(_ codes: SIMD3<Double>) -> Lab {
        func chroma(_ code: Double) -> Double {
            let x = signedBoundary > 0 && code >= signedBoundary ? code - (maxCode + 1) : code
            return (x - bias) / chromaScale
        }
        return [min(100, codes.x * 100 / lightMax), chroma(codes.y), chroma(codes.z)]
    }

    package func encode(_ lab: Lab) -> SIMD3<Double> {
        func chroma(_ value: Double) -> Double {
            let code = (value.isNaN ? 0 : value) * chromaScale + bias
            guard signedBoundary > 0 else { return min(maxCode, max(0, code)).rounded() }
            let signed = min(signedBoundary - 1, max(-signedBoundary, code)).rounded()
            return signed < 0 ? signed + (maxCode + 1) : signed
        }
        return [min(lightMax, max(0, (lab.x.isNaN ? 0 : lab.x) * lightMax / 100)).rounded(), chroma(lab.y), chroma(lab.z)]
    }
}
