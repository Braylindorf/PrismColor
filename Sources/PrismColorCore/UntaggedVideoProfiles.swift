/// Signal metadata for known legacy ICC files without CICP. An identity match restricts
/// working-space qualification only. Embedded bytes always go to the linked CMM unchanged.
/// A name collision with an SDR profile must never change document capabilities.
let untaggedVideoDigests: Set<String> = [
    "1e60c1602679f016a5d2266712dac75ef8e901725d734dd31d4aaf3be25d115c",  // P3 D65 PQ
    "43244a4817c12ca8e4ba0f78ed0b896462924dbfeea1b06f19e76cc9b6591f38",  // P3 D65 PQ W100
    "c3a331dc6c24c2997a2d8b279d6936c1faa7c24cf6dd187730dec524154739da",  // P3 D65 PQ W203
    "079359de7e03993d6f85058492fa50f9237cf3898a445848856271b452a877f2",  // P3 D65 PQ W300
    "95a26b65c81bb433f15c2e612304fa15c6b3c4e99f9222f67a9ce238d0831a5b",  // P3 DCI PQ
    "a2e613d9c7716b36ece75b6e8fab01b550c324c8a9c62deaf0e04445bcf54b4f",  // Rec.2100 HLG Scene W100
    "aec31a96e5d0b5436c166f7c015ebbad898c8856df833420f8bb8ef310240f2d",  // Rec.2100 HLG Scene W63
    "8c58dd8c34bcb18b208354e36b15ad00b8784519f327bfb07f34835fc343d2b6",  // Rec.2100 HLG Scene W75
    "fc447137e1ea432c160c0edcb12d5f99220bd43586eac9d6d33f03c9cdd27a0a",  // Rec.2100 HLG Scene W81
    "fdc63a7a5023eaadcb1c6c98414212507a71af64e7f51ed7230007d7b03af918",  // Rec.2100 HLG W100
    "5bff43919eb1a37bfeaf22cda9f6bed420fee7e68bcfdb1dea940e58fd7378e7",  // Rec.2100 HLG W1000
    "aa7785183ab56461ff01844edebc9644a3bca5e44d4143d3205dba887ee00445",  // Rec.2100 HLG W203
    "3e8f430fafc67610495137ba348bde0f5e06252ea0780f0d28e52373f84b3a7a",  // Rec.2100 HLG W300
    "e333f8242594ac5c29a9b68ca9b934baa5e06662b4882ee0fae02564ef10bee0",  // Rec.2100 PQ
    "08c7011773f3ea9d1f0992136a6ea966a8ccecd4a7a6e65c88c6ff34d12d8e59",  // Rec.2100 PQ W100
    "bb60f07dff51ad1649f5efa70024a80e05873baf59f908f12eb2078e17b9bad0",  // Rec.2100 PQ W10000
    "6589c14bd54daf4f95156b287682fefb651a014d50386867771f82c7e407247b",  // Rec.2100 PQ W203
    "a0091b2ac612a5e549fb21a9d3e389f76390eae5b40afbcc256a76096df09508",  // Rec.2100 PQ W300
    "4df7079254de7f723ca9396413c6fcd433844ffbed2016e72e7cce5dc04c62bb",  // Rec.709 HLG Scene W100
    "c2f1788fa2b0a4257c1ed795e8cdd5055bdc2f3cf364e4292b97099145667db2",  // Rec.709 HLG Scene W63
    "2839dc20c4cb8052e6384dbf7499c9d0b436a153f5d5eafde93033d0e12a3a6d",  // Rec.709 HLG Scene W75
    "47f2596a4c51d1e8fa01fd53b0cff81c32e62b95c06c7cf0bcd87376e8cb84c8",  // Rec.709 HLG Scene W81
    "8d36a5b0f4a16d3affd4a5b6c07765c60ccadd71647345fb76484b486e2c6d62",  // Rec.709 PQ
    "e13dbc943c7772098c90c8f4bb33c4d229afc718afe273c5f26b9ae6cae6ddc9",  // Rec.709 PQ W100
    "8f7b47ac640c5be2984be841544317f74dfc73633f63dc1e02f3b68a85aa9e20",  // Rec.709 PQ W203
    "6af1d69ebb4d42f54a18f4bd9b9bd5ff6ddbb6452ef90748c7336fa870c0848f",  // Rec.709 PQ W300
    "9df257a383ffe51ce99a72b167842e7e9ec5f5e5975157a4c26d8e5b8d4ccacc",  // Rec.709 V-Log
]
