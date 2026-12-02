// macOS system profiles by digest. No specimen payload is stored in this package.
let specimenDigests = [
    "AdobeRGB1998.icc": "304f569a83c1e5eddaddac54e99ed03339333db013738bb499ab64f049887e28",
    "DCI(P3) RGB.icc": "651a3f9c51ac383fa0a099374bd1e5030f45e6dc6af2520eadb151c0dc8fe3df",
    "Display P3.icc": "0ff6958f98684c61f6bbdce1368ddeaf3873baf84545baba482e920d92a914c0",
    "Generic Gray Gamma 2.2 Profile.icc":
        "73d504558e7d03ef4ff2676ba62c7553ee5bd856b45da2d330e33e012ad61fb3",
    "Generic Gray Profile.icc": "0ef4da994a2b833d54af2d4ecbb2c6654b7198ad9e6bd80ed86d684e54fd37d3",
    "ITU-2020.icc": "cbbe4e27855cdc4af796895db3c99c52bd1a727b70fdd458168d3ae570250a03",
    "ITU-709.icc": "c6f7fab7a70c5236059813295f05eb5fbf3d6f5a03335fbf1b548fce430b035b",
    "ROMM RGB.icc": "bf6680b188c0fb882e6094ea5d5ac94cc13cca6f252a98bed1be855c58bb616a",
    "sRGB Profile.icc": "2b3aa1645779a9e634744faf9b01e9102b0c9b88fd6deced7934df86b949af7e",
]

struct DifferenceLimits {
    var colorant: Double? = nil
    var white: Double? = nil
    var curve: Double? = nil
    var deltaE: Double? = nil
}

let knownDifferences: [String: DifferenceLimits] = [
    "gray.gamma22/Generic Gray Gamma 2.2 Profile.icc": .init(
        white: 0.2642, curve: 0.0086, deltaE: 2.1),
    "Generic Gray Profile.icc": .init(white: 0.2642),
    "ITU-2020.icc": .init(curve: 0.00014),
    "ITU-709.icc": .init(colorant: 0.00019),
    "ROMM RGB.icc": .init(colorant: 0.00030, curve: 0.00010),
    "sRGB Profile.icc": .init(colorant: 0.00019),
]
