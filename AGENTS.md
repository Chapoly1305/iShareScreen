# iShareScreen development and GPU resources

## Primary environment

- Develop, download datasets, process data, train, and run Linux benchmarks in
  `/home/jchen73/iShareScreen` on H100 (`jchen73@10.193.124.20`).
- Use the project-local `.venv`. Run `source dev-environment.sh` to activate it
  and configure project tool/cache paths. Keep Python dependencies in this venv.
- Preserve original datasets, frozen experiments, and unrelated working changes.
  Record new experiments separately with their configuration and evidence.
- macOS client, VideoToolbox, and Core ML playback checks require a Mac;
  H100 inference performance does not establish client-device performance.

## User-authorized GPU allocation

The user explicitly supplied these rules on 2026-10-21. They apply to future
project Goals, training, evaluation, and remote GPU work.

| Machine | Connection | GPU permission |
| --- | --- | --- |
| A5000 | `junming@10.193.124.99:15360` | Use physical GPU indices **1 and 3 only**. |
| H100 | `jchen73@10.193.124.20` | Inspect current usage first. Do not compete with another user's active GPU workload. |
| Hopper | `jchen73@hopper.orc.gmu.edu` | May request **up to 8 A100 GPUs**, subject to the scheduler's actual allocation. |
| lab | `chen@10.193.124.90` | The user permits unrestricted use of its RTX 4090 for project GPU work. |
| Other RTX 4090 | `alex@10.193.124.46:2022` | The user permits unrestricted use of this GPU for project GPU work. |

- Both the Mac and H100 SSH configurations provide `lab`, `a5000`, `hopper`
  (also its full domain), and `rtx4090` (also `other4090`). `lab` is the
  `chen@10.193.124.90` machine; `rtx4090` is `alex@10.193.124.46:2022`.
  All eight source/target combinations passed public-key-only, noninteractive
  `BatchMode=yes` SSH checks on 2026-10-21.
- A5000 device indices refer to `nvidia-smi` physical indices. Set
  `CUDA_VISIBLE_DEVICES=1,3` for jobs using both allowed GPUs; inside that process
  CUDA exposes them as logical devices 0 and 1. Do not use physical GPUs 0 or 2.
- Before using H100, inspect GPU memory, utilization, compute processes, and
  process owners. Zero instantaneous utilization alone does not mean a GPU is
  available. Do not stop or preempt another user's task to make room. If GPUs
  are occupied, use another authorized machine or wait while doing useful CPU
  work. Recheck immediately before launching.
- Request Hopper GPUs through Slurm and use only the assigned resources. An
  authorization for 8 A100s is not evidence that an allocation is currently held.
- No new GPU-usage confirmation is required within these permissions. Keep
  commands, host/GPU identities, jobs, logs, and checkpoints traceable.
- The other 4090 address and port were explicitly supplied by the user. Verify
  the actual hostname/GPU when connecting; do not count two addresses for the
  same physical machine as two GPUs.
- Keep each machine's private SSH key on that machine. Configure key-based
  access by authorizing public keys; preserve host-key verification.

## Other 4090 driver validation

- On 2026-10-21, a user-performed reboot resolved the old loaded NVIDIA kernel
  module versus updated userspace-library mismatch on `rtx4090`.
- The verified state was kernel `7.0.0-38-generic`, NVIDIA driver `595.99.02`,
  PyTorch `2.6.0+cu124`, CUDA runtime `12.4`, and an RTX 4090 with 24 GiB VRAM.
  Actual CUDA matrix multiplication, finite backward gradients, and an Adam
  parameter update passed using system driver libraries, without an
  `LD_LIBRARY_PATH` override.
- Treat these versions as a dated validation record. Recheck the current state
  when needed; do not blindly reuse the historical `595.91.07` library override
  from earlier benchmarks against the updated driver.

## Evaluation chroma convention

- On 2026-10-29 the user selected **4:2:0** for future video evaluations for
  broader applicability. Default to `yuv420p`; do not add 4:4:4 to new sweeps
  unless the user explicitly requests a chroma comparison.
- Keep completed 4:4:4 observations and frozen protocols as historical evidence.
  Present 4:2:0 as the primary comparison for the current baseline campaign.

## Current training authorization (2026-10-30)

- The user lifted the transfer-time training hold: start with a pipeline smoke
  test, then train each queued model for 100 epochs, with unattended progression
  and saved training/quality/inference-performance curves.
- The user explicitly expanded the queue to all7 models: EDSR, QuickSRNet,
  IMDN, SAFMN, PlainUSR, RT4KSR and EfRLFN. Use official pretrained initialization and fresh optimizer.
- Freeze CodeSCAN split-v1 at 9,600 train / 1,200 validation / 1,200 test. Its
  manifests and hashes are recorded in sources/codescan/split-v1/FROZEN.json.
  Add future samples in a new version; preserve original ZIP and raw sources.
- Keep Mac recordings as the primary development validation. Do not train on
  Mac or CodeSCAN validation/test. Test does not select checkpoints.
- Freeze codec-derived inputs separately at 720p / 600 Kbps / yuv420p after
  whole-frame encoding and split-isolation checks. Use an independent output
  directory for this campaign; preserve all archived experiments.

## Parallel training allocation (2026-10-30)

- The user authorized H100 physicalGPU1 for this training campaign. Check
  occupancy before launching; physicalGPU0 has another user's workload.
- lab4090 owns EDSR, QuickSRNet, PlainUSR, RT4KSR; H100 GPU1 owns IMDN,
  SAFMN, EfRLFN. Do not launch duplicate copies of a model on both hosts.
- Copy frozen codec pairs byte-for-byte; do not re-encode on H100. Record
  cross-GPU baseline rounding tolerances separately from the frozen lab run.
- Label performance curves by actual GPU/host. Different hardware timings
  do not establish one hardware-normalized forward-performance ranking.

## H100 concurrency update (2026-10-30)

- User authorized a second concurrent worker on physicalGPU1. Main H100
  service owns IMDN then SAFMN; h100-extra service owns EfRLFN only.
- Both share frozen inputs and use a shared batch/exclusive validation lock.
  Do not run forward timing concurrently with the other training batch.
- Compare aggregate throughput before claiming acceleration. Epoch wall time
  now includes contention and waits; preserve device labels and raw curves.

## Third host allocation (2026-10-30)

- User explicitly approved transferring code, official weights and frozen
  train/validation pairs to alex@10.193.124.46:2022 for training.
- alex4090 owns PlainUSR and RT4KSR; lab4090 now owns only EDSR and
  QuickSRNet. H100 retains IMDN/SAFMN plus concurrent EfRLFN.
- Use /home/alex/iShareScreen and GPU UUID
  GPU-3891ef74-6e2a-740b-1d7e-45c90726699c. Preserve existing old projects.
- Keep all seven models at100 epochs; validate copied hashes and device
  smoke/recovery before formal training. No duplicate model jobs across hosts.

## GPU0 explicit idle-resident exception (2026-10-30)

- User stated GPU0 owner is not using the card tonight, identified the
  existing process as idle, and explicitly reconfirmed use after being told
  about the resident4.6GB and automatic approval rejection. The subsequent
  start request was approved on that new authorization.
- H100 physicalGPU0 now owns SAFMN100 epochs. Preserve xli62 PID2822608;
  never stop or modify it. Refuse unexpected other GPU0 compute processes
  and check utilization before launch. GPU1 main queue now owns IMDN only,
  with EfRLFN on the concurrent GPU1 worker.

## Branches, viewer runtime and canonical checkpoints (2026-12-11)

The main use case is the Linux desktop viewer. macOS-only paths (Core ML,
MPS FP16) are hidden off macOS and need no Linux work.

### Branches

- `myMain` carries product fixes; `cs682-video-enhancement` is the research
  branch and must periodically merge `myMain`. Check what is missing with
  `git log --oneline cs682-video-enhancement..myMain` (empty = up to date).
- Last merge: myMain through `16a0224` (2026-12-11). Conflicts recur in
  `proxy/media/vtdecode.py`, `frontend/desktop/app.py`, `frontend/desktop/gpu.py`:
  keep cs682's NV12/SR rendering together with myMain's decode worker and
  paced presentation. `Renderer.resize()` must drop the ×2 SR texture.
  Since that merge, myMain's runtime option catalog (`runtime_options.py`) must
  list every `ISS_*` setting, cs682's SR settings included, and `cli.py` keeps
  cs682's `--video-bitrate-cap-kbps`.

### Running the viewer on lab (`chen@10.193.124.90`)

- `source .venv/bin/activate && iss`. The package is an editable install, so
  `iss` runs whatever branch is checked out; no reinstall after switching.
- On lab the model files (official weights, vendor sources, fine-tuned
  bundles; ~1 GB) live in **`/home/chen/isharescreen-models/super_resolution`**,
  outside the repo and outside any cache. Two symlinks point there:
  `~/.cache/isharescreen/super_resolution` (the viewer's default model home)
  and the repo's `.cache/super_resolution` (`ISS_SR_HOME` in
  `dev-environment.sh` and training scripts). Deleting either symlink loses
  nothing; recreate it with `ln -s`. Never `rm -r` a symlink with a trailing `/`.
- **Super-resolution evaluation** in the connect form locks a 1280×720 input
  (×2 → 2560×1440), matching the offline 720p protocol's input size; the live
  bitrate is still the host encoder's, not the offline 600 Kbps libx265 encode.
  GPU-only mode runs Bilinear/Bicubic/Sharpen through
  `enhancement/gpu_interpolation.py` (within ±2 levels of OpenCV).
- Still unavailable by design: ECBSR (no official ×2 checkpoint), CASR and
  SPANV2 (×4 weights, offline only).

### Frozen code: do not edit

- `src/isharescreen/enhancement/models.py` is the training adapter; its SHA256
  is pinned by `benchmarks/super_resolution/train_epochs.py:source_hashes()`
  (with `train.py`, `epochs.py`, `models.lock.json`, …). Editing it breaks
  epoch resume and `tests/test_super_resolution_sources.py`. Put live-only
  behaviour in `variants.py` or a new module.

### Canonical fine-tuned checkpoints (the published CodeSCAN results)

Source of truth: `results/evidence/test/PLAN.json` → `models[]` (epoch and
SHA256 per model). Verified copies on lab, matched by SHA256 on 2026-12-11:
`benchmarks/super_resolution/experiments/latency-4090-1k-20261103/checkpoints/`

| Model | Epoch | File | SHA256 prefix |
| --- | --- | --- | --- |
| EDSR | 25 | `edsr.pt` | `2c923e9ba954` |
| IMDN | 85 | `imdn.pt` | `13a6decaec16` |
| SAFMN | 85 | `safmn.pt` | `a891b4cfec7f` |
| QuickSRNet | 100 | `quicksrnet.pt` | `94845ddc9326` |
| PlainUSR | 30 | `plainusr.pt` | `17524b89fbbd` |
| RT4KSR | 95 | `rt4ksr.pt` | `249617cfb904` |
| EfRLFN | 100 | `efrlfn.pt` | `16b750abbd51` |

- The same seven files are committed in `weights/super_resolution/codescan-x2/`
  (with `SHA256SUMS`, added 2026-12-12). `benchmarks/super_resolution/experiments/`
  itself stays git-ignored; do not delete or move it without a verified copy.
- Re-verify with `sha256sum` before use; find others by hashing, not by name.
- `legacy-720p-600k-420-v1/weights/*-cv-fold-*.pt` are older cross-validation
  weights, not the published results.
- Installed on lab on 2026-12-11 as live bundles in
  `/home/chen/isharescreen-models/super_resolution/fine-tuned/<model>-codescan-epoch-<N>/` (shown as
  "<Model> - Fine-tuned ×2 (CodeSCAN, epoch N)"). Reinstall or install elsewhere:
  `python -m benchmarks.super_resolution.export_live --published
  results/evidence/test/PLAN.json --checkpoints <dir above>`.
- Through the viewer loader, EDSR/IMDN/SAFMN/QuickSRNet/EfRLFN reproduce the
  published `output_pixel_sha256` bit-exactly. PlainUSR and RT4KSR (pretrained
  too) differ by ≤1e-5 dB PSNR: deterministic GPU float differences, not weights.
