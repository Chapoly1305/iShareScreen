# Fine-tuned ×2 super-resolution weights (CodeSCAN, published results)

These seven checkpoints are the ones evaluated on the 1,200-sample CodeSCAN
test set in [results/README.md](../../../results/README.md). Their epochs and
SHA256 values match `results/evidence/test/PLAN.json` → `models[]`, and
`SHA256SUMS` in this folder (`sha256sum -c SHA256SUMS`).

| Model | Epoch | File | Mac val PSNR (dB) | CodeSCAN test PSNR (dB) |
| --- | ---: | --- | ---: | ---: |
| EDSR | 25 | `edsr.pt` | 31.504 | 36.213 |
| IMDN | 85 | `imdn.pt` | 31.362 | 36.114 |
| SAFMN | 85 | `safmn.pt` | 30.806 | 35.402 |
| EfRLFN | 100 | `efrlfn.pt` | 29.810 | 33.985 |
| QuickSRNet | 100 | `quicksrnet.pt` | 29.689 | 33.561 |
| PlainUSR | 30 | `plainusr.pt` | 29.500 | 33.153 |
| RT4KSR | 95 | `rt4ksr.pt` | 28.975 | 32.497 |

Each file is a dict with `state_dict`, `epoch`, `mac_psnr` and `binding`
(the training-configuration hash). Load it through the training adapter in
`src/isharescreen/enhancement/models.py`, which needs the official
architecture sources (`vendor/`) in the model home.

Install them as live viewer bundles:

```bash
python -m benchmarks.super_resolution.export_live --published results/evidence/test/PLAN.json --checkpoints weights/super_resolution/codescan-x2
```

Training: official pretrained initialization, 100 epochs on CodeSCAN split-v1
train (9,600), 720p / 600 Kbps / yuv420p libx265 inputs. The epoch was chosen
by Mac-recording validation PSNR; the test set was not used for selection.
Training records are in
`benchmarks/super_resolution/experiments/codescan-720p-600k-420-v1/`
(git-ignored, development hosts only).
