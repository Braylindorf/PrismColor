import Foundation
import simd

public typealias XYZ = SIMD3<Double>
public typealias Lab = SIMD3<Double>

public struct Chromaticity: Hashable, Sendable {
    public let x, y: Double
    public init(_ x: Double, _ y: Double) {
        self.x = x
        self.y = y
    }
    public func xyz(luminance: Double = 1) -> XYZ {
        let scale = luminance / y
        return [scale * x, luminance, scale * (1 - x - y)]
    }
    public init?(xyz: XYZ) {
        let sum = xyz.sum()
        guard sum.isFinite, sum != 0 else { return nil }
        self.init(xyz.x / sum, xyz.y / sum)
    }
    public static let d65 = Self(0.3127, 0.3290)
    /// SMPTE ST 2065-1:2021, Academy Color Encoding Specification, §4.2.4 Table 2.
    public static let acesWhite = Self(0.32168, 0.33767)
    /// SMPTE RP 431-2:2011, D-Cinema Quality — Reference Projector and Environment, Table A.4 (White-2).
    public static let dciWhite = Self(0.3140, 0.3510)
}

/// The full chromatic adaptation transform an RGB encoding requests for analytic conversion.
public enum ChromaticAdaptation: Equatable, Sendable {
    case bradford, cat02, cat16
}

public enum Colorimetry {
    /// ICC.1 PCS illuminant (Y = 1).
    public static let d50: XYZ = [0.9642, 1, 0.8249]

    public static func bradford(from source: XYZ, to destination: XYZ) -> simd_double3x3 {
        let cone = simd_double3x3(rows: [
            [0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296],
        ])
        return cone.inverse * simd_double3x3(diagonal: (cone * destination) / (cone * source)) * cone
    }

    /// Full CAT02 between the chromaticities of two XYZ whites with positive luminance.
    public static func cat02(from source: XYZ, to destination: XYZ) -> simd_double3x3 {
        // Moroney et al., The CIECAM02 Color Appearance Model (2002), Eq. (7), adopted in CIE 159:2004.
        let cone = simd_double3x3(rows: [
            [0.7328, 0.4296, -0.1624], [-0.7036, 1.6975, 0.0061], [0.0030, 0.0136, 0.9834],
        ])
        return fullAdaptation(cone: cone, from: source, to: destination)
    }

    /// Full CAT16 between the chromaticities of two XYZ whites with positive luminance.
    public static func cat16(from source: XYZ, to destination: XYZ) -> simd_double3x3 {
        // Li et al., Comprehensive color solutions: CAM16, CAT16, and CAM16-UCS (2017), Eq. (18).
        let cone = simd_double3x3(rows: [
            [0.401288, 0.650173, -0.051461], [-0.250268, 1.204414, 0.045854], [-0.002079, 0.048952, 0.953127],
        ])
        return fullAdaptation(cone: cone, from: source, to: destination)
    }

    private static func fullAdaptation(cone: simd_double3x3, from source: XYZ, to destination: XYZ) -> simd_double3x3 {
        // One-step cone scaling at D = 1. Unit-Y whites incorporate the luminance ratio in Li et al., Eq. (21).
        let sourceResponse = cone * (source / source.y)
        let destinationResponse = cone * (destination / destination.y)
        return cone.inverse * simd_double3x3(diagonal: destinationResponse / sourceResponse) * cone
    }

    public static func lab(_ xyz: XYZ) -> Lab {
        let d = 6.0 / 29
        func f(_ t: Double) -> Double { t > d * d * d ? cbrt(t) : t / (3 * d * d) + 4.0 / 29 }
        let v = xyz / d50
        return [116 * f(v.y) - 16, 500 * (f(v.x) - f(v.y)), 200 * (f(v.y) - f(v.z))]
    }

    public static func xyz(_ lab: Lab) -> XYZ {
        let y = (lab.x + 16) / 116
        let d = 6.0 / 29
        func inverse(_ t: Double) -> Double { t > d ? t * t * t : 3 * d * d * (t - 4.0 / 29) }
        return d50 * XYZ(inverse(y + lab.y / 500), inverse(y), inverse(y - lab.z / 200))
    }

    public static func deltaE76(_ a: Lab, _ b: Lab) -> Double { simd_distance(a, b) }
    /// CIEDE2000 color difference with unit lightness, chroma and hue weights.
    public static func deltaE2000(_ lhs: Lab, _ rhs: Lab) -> Double {
        let rad = Double.pi / 180
        let meanC = (hypot(lhs.y, lhs.z) + hypot(rhs.y, rhs.z)) / 2
        func chromaWeight(_ c: Double) -> Double {
            let c7 = pow(c, 7)
            return sqrt(c7 / (c7 + pow(25.0, 7)))
        }
        let scale = 1 + (1 - chromaWeight(meanC)) / 2
        let a = lhs.y * scale
        let b = rhs.y * scale
        let c1 = hypot(a, lhs.z)
        let c2 = hypot(b, rhs.z)
        func hue(_ a: Double, _ b: Double) -> Double {
            let h = atan2(b, a) / rad
            return h < 0 ? h + 360 : h
        }
        let h1 = hue(a, lhs.z)
        let h2 = hue(b, rhs.z)
        var dh = h2 - h1
        var h = (h1 + h2) / 2
        if c1 * c2 == 0 {
            dh = 0
            h = h1 + h2
        } else if abs(dh) > 180 {
            dh += dh > 0 ? -360 : 360
            h += h1 + h2 < 360 ? 180 : -180
        }
        let c = (c1 + c2) / 2
        let l50 = (lhs.x + rhs.x) / 2 - 50
        let t =
            1 - 0.17 * cos((h - 30) * rad) + 0.24 * cos(2 * h * rad)
            + 0.32 * cos((3 * h + 6) * rad) - 0.20 * cos((4 * h - 63) * rad)
        let dl = (rhs.x - lhs.x) / (1 + 0.015 * l50 * l50 / sqrt(20 + l50 * l50))
        let dc = (c2 - c1) / (1 + 0.045 * c)
        let dH = 2 * sqrt(c1 * c2) * sin(dh * rad / 2) / (1 + 0.015 * c * t)
        let r = -2 * chromaWeight(c) * sin(60 * rad * exp(-pow((h - 275) / 25, 2)))
        return sqrt(dl * dl + dc * dc + dH * dH + r * dc * dH)
    }
}

/// CIE xyY. Zero tristimulus sum has no chromaticity.
public struct XyY: Sendable, Hashable {
    public let chromaticity: Chromaticity
    public let luminance: Double
    public init(chromaticity: Chromaticity, luminance: Double) {
        self.chromaticity = chromaticity
        self.luminance = luminance
    }
    public init?(xyz: XYZ) {
        guard let chromaticity = Chromaticity(xyz: xyz) else { return nil }
        self.init(chromaticity: chromaticity, luminance: xyz.y)
    }
    public var xyz: XYZ { chromaticity.xyz(luminance: luminance) }
}
