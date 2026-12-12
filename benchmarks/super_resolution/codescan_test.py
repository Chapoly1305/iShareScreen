"""Frozen, resumable held-out CodeSCAN evaluation; never selects checkpoints."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time

import cv2
import numpy as np
from PIL import Image
import torch

from benchmarks.super_resolution.benchmark_best_latency import guard
from benchmarks.super_resolution.codescan_campaign import data
from benchmarks.super_resolution.legacy_validation_compare import adapter, display
from benchmarks.super_resolution.train import perceptual_network
from benchmarks.super_resolution.training_state import atomic_json, fingerprint
from benchmarks.super_resolution.validation_gpu_quality import quality
from benchmarks.super_resolution.video_perceptual import normalized_tensor
from isharescreen.enhancement.models import sha256


def read(path):
    return json.loads(path.read_text())


def verify_inputs(root):
    plan = read(root / "PLAN.json")
    for rel, digest in plan["files_sha256"].items():
        assert sha256(root / rel) == digest, rel
    assert sha256(Path(__file__)) == plan["evaluator_sha256"]
    assert sha256(Path(data.__file__)) == plan["codec_source_sha256"]
    return plan


def prepare(root, project, workers):
    plan = verify_inputs(root)
    manifests = {
        s: read(root / "inputs" / f"{s}.json")["rows"]
        for s in ("train", "validation", "test")
    }
    rows = manifests["test"]
    assert len(rows) == 1200 and all(r["split"] == "test" for r in rows)
    for key in (
        "id",
        "sample",
        "group_id",
        "repository",
        "directory_sha256",
        "normalized_source_sha256",
    ):
        test = {
            r[key]
            for r in rows
            if r.get(key)
            and not (key == "normalized_source_sha256" and r["source_empty"])
        }
        other = {
            r[key]
            for s in ("train", "validation")
            for r in manifests[s]
            if r.get(key)
            and not (key == "normalized_source_sha256" and r["source_empty"])
        }
        assert not (test & other), key
    for role in ("img.png", "bw.png", "source.txt"):
        test = {
            r["files"][role]
            for r in rows
            if role != "source.txt" or not r["source_empty"]
        }
        other = {
            r["files"][role]
            for s in ("train", "validation")
            for r in manifests[s]
            if role != "source.txt" or not r["source_empty"]
        }
        assert not test & other, role
    assert len({r["id"] for r in rows}) == len(rows)
    assert len({r["files"]["img.png"] for r in rows}) == len(rows)
    ffmpeg = subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
    assert ffmpeg == plan["recipe"]["ffmpeg_version"], (
        ffmpeg,
        plan["recipe"]["ffmpeg_version"],
    )
    for key, value in data.RECIPE.items():
        assert plan["recipe"][key] == value, key
    raw = data.extract(project, root, rows)
    binding = fingerprint(plan)
    results = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(data.encode_sample, root, raw, row, binding) for row in rows
        ]
        for future in as_completed(futures):
            results.append(future.result())
            atomic_json(
                root / "STATUS.json",
                dict(
                    stage="encoding",
                    done=len(results),
                    total=len(rows),
                    elapsed_s=time.time() - started,
                ),
            )
            if len(results) % 10 == 0:
                print("ENCODED", len(results), "/", len(rows), flush=True)
    keys = (
        "source_sha256",
        "lr_sha256",
        "hr_sha256",
        "lr_pixel_sha256",
        "hr_pixel_sha256",
    )
    forbidden = read(root / "inputs" / "prior-pair-hashes.json")
    for key in keys:
        values = [r[key] for r in results]
        assert len(set(values)) == len(values), ("within-test duplicate", key)
        assert not set(values) & set(forbidden[key]), (
            "test overlaps train/validation",
            key,
        )
    languages = {r["id"]: r["language"] for r in rows}
    for row in results:
        row["language"] = languages[row["id"]]
    atomic_json(
        root / "DATA.json",
        dict(
            complete=True,
            binding=binding,
            isolation_passed=True,
            rows=sorted(results, key=lambda r: r["id"]),
        ),
    )
    print("TEST INPUTS FROZEN", len(results), flush=True)


def evaluate(root, weights):
    plan = verify_inputs(root)
    dataset = read(root / "DATA.json")
    assert dataset["complete"] and dataset["isolation_passed"]
    assert dataset["binding"] == fingerprint(plan)
    rows = dataset["rows"]
    assert len(rows) == 1200 and all(r["split"] == "test" for r in rows)
    for row in rows:
        for role in ("lr", "hr"):
            assert sha256(root / row[role]) == row[role + "_sha256"]
    for model in plan["models"]:
        assert (
            sha256(weights / "checkpoints" / (model["model"] + ".pt"))
            == model["sha256"]
        )
    gpu = guard()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    perceptual, lpips_provenance = perceptual_network("cuda:0")
    methods = [("bicubic", None, None)]
    for model in plan["models"]:
        for variant in ("pretrained", "finetuned"):
            methods.append((model["model"] + "-" + variant, model, variant))
    provenance = dict(
        plan_sha256=sha256(root / "PLAN.json"),
        data_sha256=sha256(root / "DATA.json"),
        gpu=gpu,
        host=platform.node(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        lpips=lpips_provenance,
    )
    prior = root / "EVALUATION.json"
    if prior.exists():
        old = read(prior)
        for key in ("plan_sha256", "data_sha256", "lpips"):
            assert old[key] == provenance[key], key
    else:
        atomic_json(prior, provenance)
    output = root / "metrics"
    output.mkdir(exist_ok=True)
    for name, model, variant in methods:
        guard()
        path = output / (name + ".jsonl")
        existing = []
        if path.exists():
            # Recover only a truncated final record after an interrupted write.
            chunks = path.read_bytes().splitlines(keepends=True)
            if chunks and not chunks[-1].endswith(b"\n"):
                path.with_suffix(".interrupted").write_bytes(chunks[-1])
                path.write_bytes(b"".join(chunks[:-1]))
            existing = [json.loads(line) for line in path.read_text().splitlines()]
        assert [r["id"] for r in existing] == [r["id"] for r in rows[: len(existing)]]
        assert all(
            r["method"] == name and r["plan_sha256"] == provenance["plan_sha256"]
            for r in existing
        )
        if len(existing) == len(rows):
            continue
        wrapper = None
        checkpoint = None
        if model:
            wrapper = adapter(model["model"], "cuda:0")
            assert wrapper.provenance["checkpoint_sha256"] == model["official_sha256"]
            checkpoint = model["official_sha256"]
            if variant == "finetuned":
                payload = torch.load(
                    weights / "checkpoints" / (model["model"] + ".pt"),
                    map_location="cpu",
                    weights_only=True,
                )
                torch.nn.Module.load_state_dict(
                    wrapper.model, payload["state_dict"], strict=True
                )
                wrapper.model.eval().requires_grad_(False)
                checkpoint = model["sha256"]
                del payload
        started = time.time()
        with path.open("a", buffering=1) as f, torch.inference_mode():
            for i in range(len(existing), len(rows)):
                if i % 25 == 0:
                    guard()
                row = rows[i]
                low = np.asarray(Image.open(root / row["lr"]).convert("RGB"))
                high = np.asarray(Image.open(root / row["hr"]).convert("RGB"))
                pred = (
                    display(wrapper, low)
                    if wrapper
                    else cv2.resize(low, (1920, 1080), interpolation=cv2.INTER_CUBIC)
                )
                q = quality(high, pred)
                q["lpips"] = float(
                    perceptual(
                        normalized_tensor(high, "cuda:0"),
                        normalized_tensor(pred, "cuda:0"),
                    ).item()
                )
                assert all(np.isfinite(q[k]) for k in ("psnr", "ssim", "lpips"))
                record = dict(
                    id=row["id"],
                    language=row["language"],
                    method=name,
                    checkpoint_sha256=checkpoint,
                    plan_sha256=provenance["plan_sha256"],
                    output_pixel_sha256=hashlib.sha256(pred.tobytes()).hexdigest(),
                    **q,
                )
                f.write(json.dumps(record) + "\n")
                atomic_json(
                    root / "STATUS.json",
                    dict(
                        stage="evaluation",
                        method=name,
                        done=i + 1,
                        total=len(rows),
                        elapsed_s=time.time() - started,
                    ),
                )
                if (i + 1) % 50 == 0:
                    print("SCORED", name, i + 1, "/", len(rows), flush=True)
        del wrapper
        gc.collect()
        torch.cuda.empty_cache()
    summaries = []
    for name, _, _ in methods:
        records = [
            json.loads(line)
            for line in (output / (name + ".jsonl")).read_text().splitlines()
        ]
        assert len(records) == len(rows)
        summaries.append(
            dict(
                method=name,
                count=len(records),
                **{
                    k: float(np.mean([r[k] for r in records]))
                    for k in ("psnr", "ssim", "lpips")
                },
                by_language={
                    lang: {
                        k: float(
                            np.mean([r[k] for r in records if r["language"] == lang])
                        )
                        for k in ("psnr", "ssim", "lpips")
                    }
                    for lang in sorted({r["language"] for r in records})
                },
            )
        )
    atomic_json(
        root / "RESULTS.json",
        dict(
            complete=True,
            test_samples=1200,
            methods=15,
            selection="Pre-locked validation checkpoints; no test selection or tuning",
            scope=plan["scope"],
            rows=summaries,
            provenance=provenance,
        ),
    )
    atomic_json(root / "STATUS.json", dict(stage="complete", scored=18000))
    print("COMPLETE: 15 methods x 1200 held-out test samples", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "evaluate", "all"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    try:
        if args.action in ("prepare", "all"):
            prepare(args.root, args.project, args.workers)
        if args.action in ("evaluate", "all"):
            evaluate(args.root, args.weights)
    except BaseException as error:
        atomic_json(
            args.root / "FAILED.json", dict(error=repr(error), time=time.time())
        )
        raise


if __name__ == "__main__":
    main()
