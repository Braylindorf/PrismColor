extension LogCurve {
    func evaluateBroadcast<S: CurveScalar>(_ x: S, inverse: Bool, behavior: VideoBehaviorVersion) -> S {
        switch (behavior, self) {
        case (.v1, .log3G10), (.v2, .log3G10):
            // RED, White Paper on REDWideGamutRGB and Log3G10, 915-0187 Rev C (Nov 2017),
            // p. 4 "Equations": a, b, c and the linear extension's gradient g.
            let a = S(0.224282)
            let b = S(155.975327)
            let offset = S(0.01)
            let slope = S(15.1927)
            if inverse {
                let shifted = x + offset
                return S.below(shifted, S(0), { shifted * slope }, { a * S.logTen(S(1) + b * shifted) })
            }
            let shifted = S.below(x, S(0), { x / slope }, { (S.power(S(10), x / a) - S(1)) / b })
            return shifted - offset

        case (.v1, .canonLog2), (.v2, .canonLog2):
            // Canon, Canon Log Gamma Curves (Nov 2018), Appendix [2] revised Full % equations.
            // Appendix [4] gives reflectance = 0.9 × the equations' scene-linear input.
            let reflection = S(0.9)
            let slope = S(0.24136077)
            let scale = S(87.099375)
            let black = S(0.092864125)
            if inverse {
                let linear = x / reflection
                let log = slope * S.logTen(S(1) + scale * S.magnitude(linear))
                return black + S.signed(log, linear)
            }
            let code = x - black
            let linear = (S.power(S(10), S.magnitude(code) / slope) - S(1)) / scale
            return S.signed(linear, code) * reflection

        case (.v1, .canonLog3), (.v2, .canonLog3):
            // Canon, Canon Log Gamma Curves (Nov 2018), Appendix [3] Full % equations:
            // both log offsets, the shared log coefficients, linear branch and both sets of cuts.
            // Appendix [4] gives the reflectance scale.
            let reflection = S(0.9)
            let logSlope = S(0.36726845)
            let logScale = S(14.98325)
            let lowerOffset = S(0.12783901)
            let upperOffset = S(0.12240537)
            let toeSlope = S(1.9754798)
            let black = S(0.12512219)
            if inverse {
                let linear = x / reflection
                return S.below(
                    linear, S(-0.014),
                    { lowerOffset - logSlope * S.logTen(S(1) - logScale * linear) },
                    {
                        S.below(
                            S(0.014), linear,
                            { upperOffset + logSlope * S.logTen(S(1) + logScale * linear) },
                            { toeSlope * linear + black })
                    })
            }
            let linear = S.below(
                x, S(0.097465473),
                { (S(1) - S.power(S(10), (lowerOffset - x) / logSlope)) / logScale },
                {
                    S.below(
                        S(0.15277891), x,
                        { (S.power(S(10), (x - upperOffset) / logSlope) - S(1)) / logScale },
                        { (x - black) / toeSlope })
                })
            return linear * reflection

        case (.v1, .blackmagicFilmGen5), (.v2, .blackmagicFilmGen5):
            // Blackmagic Generation 5 Color Science Technical Reference (May 2021), printed p. 2
            // "Blackmagic Film Generation 5 (OETF)": parameters A–E, LIN_CUT and derived LOG_CUT.
            let a = S(0.08692876065491224)
            let b = S(0.005494072432257808)
            let c = S(0.5300133392291939)
            let d = S(8.283605932402494)
            let e = S(0.09246575342465753)
            let linearCut = S(0.005)
            if inverse {
                return S.below(x, linearCut, { d * x + e }, { a * S.naturalLog(x + b) + c })
            }
            let codeCut = d * linearCut + e
            return S.below(x, codeCut, { (x - e) / d }, { S.exponential((x - c) / a) - b })

        case (.v1, .fLog), (.v2, .fLog):
            // Fujifilm F-Log Data Sheet v1.2, §2-3: both formulas with a, b, c, d, e, f, cut1 and cut2.
            return fujifilmLog(
                x, inverse: inverse, a: S(0.555556), b: S(0.009468), c: S(0.344676), d: S(0.790453),
                e: S(8.735631), f: S(0.092864), linearCut: S(0.00089), codeCut: S(0.100537775223865))

        case (.v1, .fLog2), (.v2, .fLog2):
            // Fujifilm F-Log2 Data Sheet v1.1, §2-3: both formulas with a, b, c, d, e, f, cut1 and cut2.
            return fujifilmLog(
                x, inverse: inverse, a: S(5.555556), b: S(0.064829), c: S(0.245281), d: S(0.384316),
                e: S(8.799461), f: S(0.092864), linearCut: S(0.000889), codeCut: S(0.100686685370811))

        case (.v1, .nLog), (.v2, .nLog):
            // Nikon N-Log Specification Document v1.0.0 (Sep 2018), §2:
            // reflectance/cubic toe and natural log, with code coefficients in 10-bit units.
            let maxCode = 1023.0
            let toeScale = S(650)
            let toeOffset = 0.0075
            let logSlope = S(150)
            let logOffset = S(619)
            if inverse {
                return S.below(
                    x, S(0.328),
                    {
                        // Split the published offset so Float retains its residual near the cube root's zero.
                        let high = Double(Float(toeOffset))
                        let shifted = (x + S(high)) + S(toeOffset - high)
                        let root = S.power(S.magnitude(shifted), S(1.0 / 3))
                        return (toeScale * S.signed(root, shifted)) / S(maxCode)
                    },
                    { (logSlope * S.naturalLog(x) + logOffset) / S(maxCode) })
            }
            let code = x * S(maxCode)
            let codeCut = 452 / maxCode
            let high = Double(Float(codeCut))
            // Keep Float and Metal on the low branch when their nearest Float is below 452 / 1023.
            return S.below(
                x - S(high), S(codeCut - high),
                {
                    let scaled = code / toeScale
                    return scaled * scaled * scaled - S(toeOffset)
                },
                { S.exponential((code - logOffset) / logSlope) })

        case (.v1, .dLog), (.v2, .dLog):
            // DJI, White Paper on D-Log and D-Gamut of DJI Cinema Color System (Zenmuse X9,
            // rev. 1.0, Feb 2022), pp. 3–4: native-EI forward and published rounded inverse.
            let toeSlope = S(6.025)
            let black = S(0.0929)
            let scale = S(0.9892)
            let offset = S(0.0108)
            if inverse {
                return S.below(
                    S(0.0078), x,
                    { S(0.256663) * S.logTen(scale * x + offset) + S(0.584555) },
                    { toeSlope * x + black })
            }
            return S.below(
                S(0.14), x,
                { (S.power(S(10), S(3.89616) * x - S(2.27752)) - offset) / scale },
                { (x - black) / toeSlope })

        case (.v1, _), (.v2, _):
            preconditionFailure("\(self) is not a broadcast or mirrorless log curve.")
        }
    }

    private func fujifilmLog<S: CurveScalar>(
        _ x: S, inverse: Bool, a: S, b: S, c: S, d: S, e: S, f: S, linearCut: S, codeCut: S
    ) -> S {
        if inverse {
            return S.below(x, linearCut, { e * x + f }, { c * S.logTen(a * x + b) + d })
        }
        return S.below(x, codeCut, { (x - f) / e }, { (S.power(S(10), (x - d) / c) - b) / a })
    }
}
