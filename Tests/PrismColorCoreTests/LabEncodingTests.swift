import PrismColorCore
import Testing

@Test func labFileCodes() {
    let white = Lab(100, 0, 0)
    let patches: [(LabEncoding, SIMD3<UInt8>, SIMD3<UInt16>)] = [
        (.tiffCIELab, [255, 0, 0], [65535, 0, 0]),
        (.tiffICCLab, [255, 128, 128], [65280, 32768, 32768]),
        (.iccPCS, [255, 128, 128], [65535, 32896, 32896]),
        (.psd, [255, 128, 128], [65535, 32768, 32768]),
    ]
    for (encoding, byte, word) in patches {
        #expect(encoding.encode8(white) == byte)
        #expect(encoding.encode16(white) == word)
        #expect(encoding.decode(byte) == white)
        #expect(abs(encoding.decode(word).y) < 0.002)
    }

    let signed = Lab(0, -128, 127)
    #expect(LabEncoding.tiffCIELab.encode8(signed) == [0, 128, 127])
    #expect(LabEncoding.tiffCIELab.encode16(signed) == [0, 32768, 32512])
    #expect(LabEncoding.tiffCIELab.decode(SIMD3<UInt16>(65535, 65535, 32767)) == [100, -1.0/256, 32767.0/256])
    #expect(LabEncoding.tiffICCLab.decode(SIMD3<UInt16>(65535, 0x8000, 0xffff)) == [100, 0, 32767.0/256])
    #expect(LabEncoding.iccPCS.decode(SIMD3<UInt16>(65535, 0, 65535)) == [100, -128, 127])
    #expect(LabEncoding.psd.decode(SIMD3<UInt16>(65535, 0, 65535)) == [100, -128, 128])
    #expect(LabEncoding.psd.encode16([.nan, -.infinity, .infinity]) == [0, 0, 65535])

    for encoding in LabEncoding.allCases {
        let valid = (0...65535).allSatisfy { code in
            let word = UInt16(code)
            let input = SIMD3<UInt16>(word, word, word)
            let expectedLightness = encoding == .tiffICCLab ? min(word, 65280) : word
            return encoding.encode16(encoding.decode(input)) == [expectedLightness, word, word]
        }
        #expect(valid, "Round-trip all 16-bit code words for \(encoding)")
    }
}

@Test func ciede2000SharmaPairs() throws {
    // Sharma, Wu, and Dalal, supplementary test pairs, Table 1 (doi:10.1002/col.20070).
    let data = """
        50 2.6772 -79.7751 50 0 -82.7485 2.0425
        50 3.1571 -77.2803 50 0 -82.7485 2.8615
        50 2.8361 -74.0200 50 0 -82.7485 3.4412
        50 -1.3802 -84.2814 50 0 -82.7485 1
        50 -1.1848 -84.8006 50 0 -82.7485 1
        50 -0.9009 -85.5211 50 0 -82.7485 1
        50 0 0 50 -1 2 2.3669
        50 -1 2 50 0 0 2.3669
        50 2.4900 -0.0010 50 -2.4900 0.0009 7.1792
        50 2.4900 -0.0010 50 -2.4900 0.0010 7.1792
        50 2.4900 -0.0010 50 -2.4900 0.0011 7.2195
        50 2.4900 -0.0010 50 -2.4900 0.0012 7.2195
        50 -0.0010 2.4900 50 0.0009 -2.4900 4.8045
        50 -0.0010 2.4900 50 0.0010 -2.4900 4.8045
        50 -0.0010 2.4900 50 0.0011 -2.4900 4.7461
        50 2.5000 0 50 0 -2.5000 4.3065
        50 2.5000 0 73 25 -18 27.1492
        50 2.5000 0 61 -5 29 22.8977
        50 2.5000 0 56 -27 -3 31.9030
        50 2.5000 0 58 24 15 19.4535
        50 2.5000 0 50 3.1736 0.5854 1
        50 2.5000 0 50 3.2972 0 1
        50 2.5000 0 50 1.8634 0.5757 1
        50 2.5000 0 50 3.2592 0.3350 1
        60.2574 -34.0099 36.2677 60.4626 -34.1751 39.4387 1.2644
        63.0109 -31.0961 -5.8663 62.8187 -29.7946 -4.0864 1.2630
        61.2901 3.7196 -5.3901 61.4292 2.2480 -4.9620 1.8731
        35.0831 -44.1164 3.7933 35.0232 -40.0716 1.5901 1.8645
        22.7233 20.0904 -46.6940 23.0331 14.9730 -42.5619 2.0373
        36.4612 47.8580 18.3852 36.2715 50.5065 21.2231 1.4146
        90.8027 -2.0831 1.4410 91.1528 -1.6435 0.0447 1.4441
        90.9257 -0.5406 -0.9208 88.6381 -0.8985 -0.7239 1.5381
        6.7747 -0.2908 -2.4247 5.8714 -0.0985 -2.2286 0.6377
        2.0776 0.0795 -1.1350 0.9033 -0.0636 -0.5514 0.9082
        """
    for (row, line) in data.split(separator: "\n").enumerated() {
        let v = line.split(separator: " ").compactMap { Double($0) }
        try #require(v.count == 7)
        let a = Lab(v[0], v[1], v[2])
        let b = Lab(v[3], v[4], v[5])
        #expect(abs(Colorimetry.deltaE2000(a, b) - v[6]) < 0.00005, "Sharma row \(row + 1)")
        #expect(abs(Colorimetry.deltaE2000(b, a) - v[6]) < 0.00005, "Reversed Sharma row \(row + 1)")
    }
}
