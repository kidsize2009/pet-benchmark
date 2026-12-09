import os
p = os.path.join(os.path.dirname(__file__), "..", "..", "out", "audit", "colourfix1", "index.html")
s = open(p, encoding="utf8").read()
s = s.replace("<title>Mikki pack colour audit</title>", "<title>Mikki pack colour audit - colourfix1</title>")
s = s.replace("<h1>Mikki pack colour audit</h1>", "<h1>Mikki pack colour audit - colourfix1</h1>")
s = s.replace(
    "250 clip files, full duration, 720×1280, decoded as the phone would: limited/tv range, BT.709, full-range RGB.",
    "221 clip files (the manifest's 221 unique files), full duration, 720×1280, decoded honouring each stream tag: limited/tv range, BT.709, full-range RGB.",
)
s = s.replace(
    "All clips exceed the tint and seam thresholds against their phase PNG. A BT.601 decode of the same walls is ~1–2 levels from the plate, so the pack appears to carry BT.601 coefficients under BT.709 tags; the phone path measured here is BT.709. See the report for the matrix diagnostic.",
    "colourfix1: static zones are now ~1–1.5 levels from the phase plate (day wall 1.27, armchair 1.38; morning armchair 0.76; evening armchair 1.15). Remaining tint/seam flags are mostly the CRF-18 limited-range codec round-trip; see compare.json and pet-benchmark-colourfix1.md.",
)
open(p, "w", encoding="utf8").write(s)
print("patched", p)
