# Human blind preference test (super-resolution quality only)

Test `blind-ab-20261211` (2026-12-11): 148 single-blind side-by-side trials,
rated by jchen73 and ry. Speed is not part of the test, and nothing here
selects checkpoints.

## Method

- **Scenes:** 53 scenes in 11 content categories, listed in
  `benchmarks/super_resolution/blind_ab_scenes.json`.
  - 50 real recordings and views.
  - Synthetic font-size, colour, CJK, slide, spreadsheet and UI scenes made by
    `blind_ab_synthetic.py`.
  - 3 CodeSCAN test frames.
- **Degradation:** each scene is re-encoded with the CodeSCAN test protocol
  (720p / 600 Kbps / 4:2:0 libx265, frame 45) by
  `benchmarks/super_resolution/blind_ab.py`.
- **Display:** each method's native ×2 output (2560×1440) is cropped to 800×560
  and shown at 1:1 physical pixels.
- **Design:** one block per question (Q1–Q5), each balanced over the
  categories, plus 12 identical-pair controls. Sides and order are random.
- **Statistics:** sign test, two-sided exact binomial over decisive votes
  (ties excluded). "No clear difference" is not proof of equality.

### Files

| Folder | Contents |
|---|---|
| `blind-ab-20261211/` | jchen73, voted in the local server |
| `blind-ab-20261211-ry/` | ry, voted with the exported kit (`blind_ab.py export-kit`) and scored with `blind_ab.py ingest` |

Each folder holds:
- `KEY.json`: what was shown. Both folders hold the same key (sha256
  `ccc76d95…`).
- `votes.jsonl`: the raw votes.
- `RATER`.
- `RESULTS.json` and `RESULTS.md`.

The ry folder adds:
- `SOURCE.json`: ry's display and system.
- `submitted.json`: the file ry sent back, unchanged. The kit was built before
  the test was renamed, so this file names the test
  `blind-ab-round2-20261211`. The key hash is the same.

The images stay in the git-ignored
`benchmarks/super_resolution/experiments/blind-ab-20261211/`.

## Conclusion

- **Our CodeSCAN fine-tuning:** it is a visible improvement over the official
  pretrained weights for six of seven models.
  - EDSR, EfRLFN, IMDN, QuickSRNet and PlainUSR are each significant
    (p < 0.01).
  - SAFMN leans the same way: 8–2, p 0.11.
  - RT4KSR shows no difference; its PSNR gain is only +0.63 dB.
  - Roughly, PSNR gains of ≥ 1.3 dB were visible to a single rater, and gains
    ≤ 1 dB mostly were not.
- **SR against simple scaling:** even the lightweight fine-tuned QuickSRNet
  (~2 ms) clearly beats Bicubic + sharpening and the viewer's bilinear scaling.
- **Large models:** fine-tuned EDSR, IMDN and SAFMN are indistinguishable from
  one another. Choose among them by speed and features.
- **The original:** it still leads the best model on PDF, spec, CJK and
  small-font text (12–4, p 0.077). The original is the 1080p frame
  Lanczos-scaled ×4/3, so it is itself slightly soft. Treat this comparison as
  approximate.
- **Coloured text:** these scenes produced mostly ties, so no method appears to
  recover the 4:2:0 chroma loss. There were few trials; this is a hint only.

Not tested: large and lightweight fine-tuned models against each other directly,
and plain Bicubic.

Limits:
- Two raters.
- 1:1 crops of the ×2 output.
- Offline 600 Kbps encodes, not the live Mac stream.
- Synthetic scenes for the font-size, colour and CJK dimensions.

## Results, both raters pooled

| Question | Comparison | A better | same | B better | p |
|---|---|---|---|---|---|
| Q1 fine-tuned vs official pretrained | all models | 76 | 80 | 4 | 3e-18 |
| | EDSR (+3.67 dB PSNR) | 12 | 4 | 0 | 0.0005 |
| | EfRLFN (+3.56 dB) | 16 | 0 | 0 | 3e-5 |
| | IMDN (+3.61 dB) | 8 | 8 | 0 | 0.008 |
| | SAFMN (+2.93 dB) | 8 | 6 | 2 | 0.11 |
| | QuickSRNet (+1.29 dB) | 19 | 12 | 1 | 4e-5 |
| | PlainUSR (+1.00 dB) | 11 | 20 | 1 | 0.006 |
| | RT4KSR (+0.63 dB) | 2 | 30 | 0 | 0.5 |
| Q2 SR vs a simple filter | QuickSRNet (ft) vs Bicubic + sharpening | 16 | 4 | 0 | 3e-5 |
| Q3 SR vs no SR in the viewer | EDSR and QuickSRNet (ft) vs bilinear | 23 | 1 | 0 | 2e-7 |
| Q4 large models | EDSR / IMDN / SAFMN (ft) among themselves | 5 | 40 | 3 | 0.73 |
| Q5 ceiling | EDSR (ft) vs original | 4 | 4 | 12 | 0.077 |

PSNR gains are fine-tuned minus pretrained, on the 1,200 CodeSCAN test images.

## Results by rater

| | jchen73 | ry |
|---|---|---|
| Setup | Linux, local server | Windows, Edge, 175 % scaling (shown 1:1) |
| Controls answered "same" | 12/12 | 11/12 (missed one RT4KSR pair on a PDF crop) |
| Left / same / right | 40 / 64 / 44 | 23 / 88 / 37 |
| Median time per trial | 7.6 s | 3.7 s |

| Comparison | jchen73 | ry |
|---|---|---|
| Q1 EDSR | 8–0–0 | 4–4–0 |
| Q1 EfRLFN | 8–0–0 | 8–0–0 |
| Q1 IMDN | 6–2–0 | 2–6–0 |
| Q1 SAFMN | 5–2–1 | 3–4–1 |
| Q1 QuickSRNet | 13–3–0 | 6–9–1 |
| Q1 PlainUSR | 5–10–1 | 6–10–0 |
| Q1 RT4KSR | 1–15–0 | 1–15–0 |
| Q2 QuickSRNet vs sharpening | 9–1–0 | 7–3–0 |
| Q3 EDSR vs bilinear | 6–0–0 | 5–1–0 |
| Q3 QuickSRNet vs bilinear | 6–0–0 | 6–0–0 |
| Q4 EDSR vs SAFMN | 4–4–0 | 0–8–0 |
| Q4 EDSR vs IMDN | 0–7–1 | 1–6–1 |
| Q4 IMDN vs SAFMN | 0–8–0 | 0–7–1 |
| Q5 EDSR vs original | 3–0–7 | 1–4–5 |

How the two raters' answers compared on the 136 non-control trials:

| Outcome | Trials |
|---|---|
| Same side picked | 50 |
| Both answered "same" | 45 |
| One answered "same", the other picked a side | 39 |
| Opposite sides picked | 2 (both Q1: a chart crop and a UI crop) |

ry answered "same" far more often but never contradicted the direction of any
comparison.

### Per-category notes (jchen73)

In Q5 the original was preferred on PDF, spec, CJK, colour, font-size, UI and
web crops; EDSR was preferred on chart, code and terminal crops. Per-category
counts for every pair are in each folder's `RESULTS.md`.
