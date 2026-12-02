import Foundation

extension FloatLookupTable {
    /// The Float32 samples start at `curves[base]`: shaper knots, then red-fastest cube vertices,
    /// with three consecutive RGB scalars per entry. The source offsets are relative to `base`.
    package func metalStatements(base: Int) throws -> (source: String, coefficients: [Float]) {
        try metalStatements(base: base, runtimeLayout: false)
    }

    /// The scalars ahead of the samples when `metalStatements(base:runtimeLayout:)` reads the layout at run time:
    /// per table present (shaper, then cube), its size, then its scaled domain minimum, scaled domain maximum and
    /// domain scale, three scalars each.
    package static let runtimeHeaderScalars = 10

    /// With `runtimeLayout`, the statements read each table's size and domain from a header at `curves[base]`
    /// ahead of the samples (`runtimeHeaderScalars` per table) instead of from literals, so the source depends only
    /// on which tables are present and the cube's interpolation, for a kernel that compiles one variant per
    /// structure (the uber kernel). The arithmetic is the same; false writes the sizes and domains into the source,
    /// as `metalStatements(base:)` does.
    package func metalStatements(base: Int, runtimeLayout: Bool) throws -> (source: String, coefficients: [Float]) {
        let shaperCount = shaper?.samples.count ?? 0
        let tables = (shaper == nil ? 0 : 1) + (cube == nil ? 0 : 1)
        let header = runtimeLayout ? Self.runtimeHeaderScalars * tables : 0
        let scalarCount = header + 3 * (shaperCount + (cube?.samples.count ?? 0))
        // Match MetalStageEmitter.maximumCoefficients and check the combined size before packing.
        guard base >= 0, base <= 16_777_216 - scalarCount else {
            throw ColorError("Stage data exceeds the coefficient buffer.")
        }

        var coefficients: [Float] = []
        coefficients.reserveCapacity(scalarCount)
        func append(_ samples: [SIMD3<Float>]) {
            for sample in samples {
                coefficients.append(sample.x)
                coefficients.append(sample.y)
                coefficients.append(sample.z)
            }
        }
        // Run-time layout: the header's indices and the size expressions that replace the literals.
        let shaperHeader = base
        var cubeHeader = base
        if runtimeLayout {
            if let shaper {
                coefficients.append(Float(shaper.samples.count))
                coefficients += Self.domainHeader(shaper.domainMin, shaper.domainMax)
                cubeHeader += Self.runtimeHeaderScalars
            }
            if let cube {
                coefficients.append(Float(cube.gridSize))
                coefficients += Self.domainHeader(cube.domainMin, cube.domainMax)
            }
        }
        let shaperLast = runtimeLayout ? "float(shaperCount - 1u)" : "\(shaperCount - 1).0f"
        let shaperCell = runtimeLayout ? "(shaperCount - 2u)" : "\(shaperCount - 2)u"

        var source = "{\n#pragma METAL fp math_mode(safe)\n  device const float* lut = curves + \(base + header);\n"
        if runtimeLayout, shaper != nil {
            source += "  uint shaperCount = uint(curves[\(shaperHeader)]);\n"
        }
        if let shaper {
            append(shaper.samples)
            source += runtimeLayout ? Self.metalDomain(header: shaperHeader + 1)
                : Self.metalDomain(shaper.domainMin, shaper.domainMax)
            source += """
                  for (uint c = 0; c < 3; ++c) {
                    if (isnan(v[c])) continue;
                    float p = clamp(input[c], lo[c], hi[c]);
                    float u = p == hi[c] ? \(shaperLast)
                        : precise::divide(p - lo[c], hi[c] - lo[c]) * \(shaperLast);
                    uint i = min(uint(u), \(shaperCell));
                    float f = u - float(i);
                    uint offset = 3u * i + c;
                    v[c] = (1.0f - f) * lut[offset] + f * lut[offset + 3u];
                  }

                """
        }
        if let cube {
            append(cube.samples)
            let n = cube.gridSize
            let last = runtimeLayout ? "float(n - 1u)" : "\(n - 1).0f"
            let cell = runtimeLayout ? "(n - 2u)" : "\(n - 2)u"
            let sizes = runtimeLayout ? "uint green = n, blue = n * n;" : "constexpr uint green = \(n)u, blue = \(n * n)u;"
            let vertexOffset = runtimeLayout && shaper != nil ? "3u * shaperCount" : "\(3 * shaperCount)"
            source += """
                  if (any(isnan(v.xyz))) {
                    v.xyz = float3(as_type<float>(0x7fc00000u));
                  } else {

                """
            if runtimeLayout { source += "    uint n = uint(curves[\(cubeHeader)]);\n" }
            source += runtimeLayout ? Self.metalDomain(header: cubeHeader + 1, indent: "    ")
                : Self.metalDomain(cube.domainMin, cube.domainMax, indent: "    ")
            source += """
                    float3 p = clamp(input, lo, hi);
                    float3 u = precise::divide(p - lo, hi - lo) * \(last);
                    u = select(u, float3(\(last)), p == hi);
                    uint3 i = min(uint3(u), uint3(\(cell)));
                    float3 f = u - float3(i);
                    \(sizes)
                    uint offset = i.x + green * i.y + blue * i.z;
                    device const packed_float3* vertices = reinterpret_cast<device const packed_float3*>(lut + \(vertexOffset));
                    device const packed_float3* cell = vertices + offset;

                """
            switch cube.interpolation {
            case .trilinear: source += Self.trilinearMetal
            case .tetrahedral: source += Self.tetrahedralMetal
            }
            source += "  }\n"
        }
        source += "}\n"
        return (source, coefficients)
    }

    private static func metalVector(_ value: SIMD3<Float>) -> String {
        "float3(\(value.x)f, \(value.y)f, \(value.z)f)"
    }

    /// The per-channel factor that scales the input and its bounds together so both differences fit in Float.
    private static func domainScale(_ lo: SIMD3<Float>, _ hi: SIMD3<Float>) -> SIMD3<Float> {
        var scale = SIMD3<Float>(repeating: 1)
        for c in 0..<3 {
            let span = Double(hi[c]) - Double(lo[c])
            if span > Double(Float.greatestFiniteMagnitude) { scale[c] = 0.5 }
            else if span < 0x1p-102 { scale[c] = 0x1p24 }
        }
        return scale
    }

    /// The run-time header's scaled minimum, scaled maximum and scale, the values `metalDomain` writes as literals.
    private static func domainHeader(_ lo: SIMD3<Float>, _ hi: SIMD3<Float>) -> [Float] {
        let scale = domainScale(lo, hi)
        return (0..<3).map { (lo * scale)[$0] } + (0..<3).map { (hi * scale)[$0] } + (0..<3).map { scale[$0] }
    }

    private static func metalDomain(_ lo: SIMD3<Float>, _ hi: SIMD3<Float>, indent: String = "  ") -> String {
        let scale = domainScale(lo, hi)
        var source = """
            \(indent)constexpr float3 lo = \(metalVector(lo * scale));
            \(indent)constexpr float3 hi = \(metalVector(hi * scale));
            \(indent)float3 input = v.xyz * \(metalVector(scale));

            """
        for c in 0..<3 where scale[c] > 1 { source += subnormalDecode(c, indent: indent) }
        return source
    }

    /// `metalDomain` with the scaled bounds and scale read from `curves[header]` (`domainHeader`'s order) and each
    /// channel's subnormal decode applied where its scale is above one.
    private static func metalDomain(header: Int, indent: String = "  ") -> String {
        func load(_ first: Int) -> String {
            "float3(curves[\(first)], curves[\(first + 1)], curves[\(first + 2)])"
        }
        var source = """
            \(indent)float3 lo = \(load(header));
            \(indent)float3 hi = \(load(header + 3));
            \(indent)float3 scale = \(load(header + 6));
            \(indent)float3 input = v.xyz * scale;

            """
        for c in 0..<3 { source += "\(indent)if (scale[\(c)] > 1.0f)\n" + subnormalDecode(c, indent: indent) }
        return source
    }

    private static func subnormalDecode(_ c: Int, indent: String) -> String {
        // Decode subnormal inputs before arithmetic that may flush them to zero. One mantissa
        // unit is 2^-149, or 2^-125 after the same 2^24 domain scaling.
        """
        \(indent){ uint bits = as_type<uint>(v[\(c)]);
        \(indent)  if ((bits & 0x7f800000u) == 0u)
        \(indent)    input[\(c)] = copysign(float(bits & 0x007fffffu) * 0x1p-125f, v[\(c)]); }

        """
    }

    private static let trilinearMetal = """
            float3 b0g0 = (1.0f - f.x) * float3(cell[0]) + f.x * float3(cell[1]);
            float3 b0g1 = (1.0f - f.x) * float3(cell[green]) + f.x * float3(cell[green + 1]);
            float3 b1g0 = (1.0f - f.x) * float3(cell[blue]) + f.x * float3(cell[blue + 1]);
            float3 b1g1 = (1.0f - f.x) * float3(cell[blue + green]) + f.x * float3(cell[blue + green + 1]);
            float3 b0 = (1.0f - f.y) * b0g0 + f.y * b0g1;
            float3 b1 = (1.0f - f.y) * b1g0 + f.y * b1g1;
            v.xyz = (1.0f - f.z) * b0 + f.z * b1;

        """

    private static let tetrahedralMetal = """
            uint first, second;
            float a, b, c;
            if (f.x >= f.y) {
              if (f.y >= f.z) { first = 1; second = green; a = f.x; b = f.y; c = f.z; }
              else if (f.x >= f.z) { first = 1; second = blue; a = f.x; b = f.z; c = f.y; }
              else { first = blue; second = 1; a = f.z; b = f.x; c = f.y; }
            } else {
              if (f.x >= f.z) { first = green; second = 1; a = f.y; b = f.x; c = f.z; }
              else if (f.y >= f.z) { first = green; second = blue; a = f.y; b = f.z; c = f.x; }
              else { first = blue; second = green; a = f.z; b = f.y; c = f.x; }
            }
            float3 origin = (1.0f - a) * float3(cell[0]);
            float3 edge = (a - b) * float3(cell[first]);
            float3 face = (b - c) * float3(cell[first + second]);
            float3 diagonal = c * float3(cell[1 + green + blue]);
            float3 result = ((origin + edge) + face) + diagonal;
            // The convex sum is finite. Weight and sum rounding can overflow at Float32's limit.
            v.xyz = select(result, copysign(float3(0x1.fffffep127f), result), isinf(result));

        """
}
