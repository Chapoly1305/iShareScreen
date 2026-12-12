# Blind preference test: blind-ab-20261211

Rater: jchen73. 148/148 votes; controls answered 'same' 12/12; left/same/right 40/64/44; median 7.6 s per trial.

1920x1080 original -> CodeSCAN test encode (720p/600 Kbps/4:2:0 libx265, frame 45) -> native x2 (2560x1440), 800x560 crop shown 1:1; 'original' and ref = aligned original, Lanczos-scaled to 2560x1440; bilinear/bicubic/sharpen are the viewer's OpenCV baselines

## Q1 — Fine-tuned (ours) vs official pretrained

| A | B | A better | same | B better | p | verdict |
|---|---|---|---|---|---|---|
| ft-plainusr-codescan-epoch-30 | plainusr | 5 | 10 | 1 | 0.219 | no clear difference (p=0.22) |
| ft-rt4ksr-codescan-epoch-95 | rt4ksr | 1 | 15 | 0 | 1 | no clear difference (p=1.00) |
| ft-quicksrnet-codescan-epoch-100 | quicksrnet-torch | 13 | 3 | 0 | 0.0002 | ft-quicksrnet-codescan-epoch-100 preferred (p=0.000244) |
| ft-efrlfn-codescan-epoch-100 | efrlfn | 8 | 0 | 0 | 0.0078 | ft-efrlfn-codescan-epoch-100 preferred (p=0.00781) |
| ft-safmn-codescan-epoch-85 | safmn | 5 | 2 | 1 | 0.219 | no clear difference (p=0.22) |
| ft-imdn-codescan-epoch-85 | imdn | 6 | 2 | 0 | 0.0312 | ft-imdn-codescan-epoch-85 preferred (p=0.0312) |
| ft-edsr-codescan-epoch-25 | edsr | 8 | 0 | 0 | 0.0078 | ft-edsr-codescan-epoch-25 preferred (p=0.00781) |

## Q2 — Lightweight SR vs Bicubic + sharpening

| A | B | A better | same | B better | p | verdict |
|---|---|---|---|---|---|---|
| ft-quicksrnet-codescan-epoch-100 | sharpen | 9 | 1 | 0 | 0.0039 | ft-quicksrnet-codescan-epoch-100 preferred (p=0.00391) |

## Q3 — SR vs the viewer without SR (bilinear scaling)

| A | B | A better | same | B better | p | verdict |
|---|---|---|---|---|---|---|
| ft-quicksrnet-codescan-epoch-100 | bilinear | 6 | 0 | 0 | 0.0312 | ft-quicksrnet-codescan-epoch-100 preferred (p=0.0312) |
| ft-edsr-codescan-epoch-25 | bilinear | 6 | 0 | 0 | 0.0312 | ft-edsr-codescan-epoch-25 preferred (p=0.0312) |

## Q4 — Large models among themselves

| A | B | A better | same | B better | p | verdict |
|---|---|---|---|---|---|---|
| ft-edsr-codescan-epoch-25 | ft-safmn-codescan-epoch-85 | 4 | 4 | 0 | 0.125 | no clear difference (p=0.12) |
| ft-edsr-codescan-epoch-25 | ft-imdn-codescan-epoch-85 | 0 | 7 | 1 | 1 | no clear difference (p=1.00) |
| ft-imdn-codescan-epoch-85 | ft-safmn-codescan-epoch-85 | 0 | 8 | 0 | 1 | no difference seen (all ties) |

## Q5 — Best model vs the original

| A | B | A better | same | B better | p | verdict |
|---|---|---|---|---|---|---|
| ft-edsr-codescan-epoch-25 | original | 3 | 0 | 7 | 0.344 | no clear difference (p=0.34) |

Sign test: two-sided exact binomial over decisive votes (ties excluded), one rater. p < 0.05 is reported as a preference; otherwise 'no clear difference' is not proof of equality.
