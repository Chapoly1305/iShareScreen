"""Single-blind pairwise preference test for super-resolution methods.

Created: 2026-12-11
Purpose: let a human rate SR quality (not speed) by blind, randomized side-by-side
         votes ("left better" / "same" / "right better"), with identical-pair
         controls, over visually chosen scenes (PDF, code, spec, web, charts,
         photos, terminals; small to large fonts, light and dark, colour),
         revealing methods only after every vote is in.
Retention: PERMANENT (human preference evidence alongside the CodeSCAN metrics)

Usage:
  python -m benchmarks.super_resolution.blind_ab prepare --out DIR
  python -m benchmarks.super_resolution.blind_ab serve DIR [--port 8765]
  python -m benchmarks.super_resolution.blind_ab report DIR [--save]
  python -m benchmarks.super_resolution.blind_ab export-kit DIR --out kit.zip   (external rater)
  python -m benchmarks.super_resolution.blind_ab ingest DIR blind-test-result-....json

DESIGN lists the questions (Q1 fine-tuned vs pretrained, Q2 vs Bicubic+sharpen,
Q3 vs bilinear, Q4 large models, Q5 vs the original); results are saved
automatically after the last vote to results/evidence/human-preference/<run>.

Scenes come from blind_ab_scenes.json (1920x1080 originals, each re-encoded here
with the exact CodeSCAN test protocol: 720p / 600 Kbps / 4:2:0 libx265, frame 45)
plus a few CodeSCAN test frames. Every method runs a native x2 upscale and one
crop per side is stored as tNNN-a.png / tNNN-b.png (tNNN-ref.png is the original).
The method behind each file is only in KEY.json; the page and its API never send
method names or originals before the last vote. Nothing here selects checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import itertools
import json
import math
from pathlib import Path
import random
import re
import subprocess
import tempfile
import threading
import time

import numpy as np

DATA = Path("benchmarks/super_resolution/experiments/codescan-test-720p-600k-420-v1")
SCENES = Path(__file__).with_name("blind_ab_scenes.json")
FT = {
    "edsr": "ft-edsr-codescan-epoch-25",
    "imdn": "ft-imdn-codescan-epoch-85",
    "safmn": "ft-safmn-codescan-epoch-85",
    "efrlfn": "ft-efrlfn-codescan-epoch-100",
    "quicksrnet": "ft-quicksrnet-codescan-epoch-100",
    "plainusr": "ft-plainusr-codescan-epoch-30",
    "rt4ksr": "ft-rt4ksr-codescan-epoch-95",
}
PRETRAINED = {"edsr": "edsr", "imdn": "imdn", "safmn": "safmn", "efrlfn": "efrlfn",
              "quicksrnet": "quicksrnet-torch", "plainusr": "plainusr", "rt4ksr": "rt4ksr"}
ORIGINAL = "original"  # the aligned 1080p original, Lanczos-scaled to the x2 size
# One question per block; each pair is (A, B, trials). A is the side the
# question is about ("is A better than B?"). Lightweight fine-tuning gains are
# 0.6-1.3 dB, so they get twice the trials of the 2.9-3.7 dB heavy models.
DESIGN = (
    dict(id="Q1", title="Fine-tuned (ours) vs official pretrained",
         pairs=[(FT[m], PRETRAINED[m], 8) for m in ("edsr", "imdn", "safmn", "efrlfn")]
         + [(FT[m], PRETRAINED[m], 16) for m in ("quicksrnet", "plainusr", "rt4ksr")]),
    dict(id="Q2", title="Lightweight SR vs Bicubic + sharpening",
         pairs=[(FT["quicksrnet"], "sharpen", 10)]),
    dict(id="Q3", title="SR vs the viewer without SR (bilinear scaling)",
         pairs=[(FT["edsr"], "bilinear", 6), (FT["quicksrnet"], "bilinear", 6)]),
    dict(id="Q4", title="Large models among themselves",
         pairs=[(FT["edsr"], FT["imdn"], 8), (FT["edsr"], FT["safmn"], 8), (FT["imdn"], FT["safmn"], 8)]),
    dict(id="Q5", title="Best model vs the original",
         pairs=[(FT["edsr"], ORIGINAL, 10)]),
)
DEFAULT_CONTROLS = 12
CHOICES = ("left", "same", "right")
IMAGE = re.compile(r"^t\d{3}-[ab]\.png$")
REFERENCE = re.compile(r"^t\d{3}-ref\.png$")
X265 = ("pools=1:frame-threads=1:keyint=60:min-keyint=1:bframes=0:rc-lookahead=0:bitrate=600:"
        "vbv-maxrate=600:vbv-bufsize=600:vbv-init=0.5:strict-cbr=1:hrd=1:log-level=info")


# ---------------------------------------------------------------- degradation
def encoder_command(output):
    """The CodeSCAN test encoder command (codescan_campaign/data.py), verbatim."""
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "warning", "-y", "-threads", "1",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", "30", "-i", "pipe:0",
        "-an", "-filter_threads", "1",
        "-vf", "scale=1280:720:flags=lanczos:in_range=full:out_range=full:out_color_matrix=bt709",
        "-c:v", "libx265", "-preset", "fast", "-tune", "zerolatency",
        "-b:v", "600000", "-minrate", "600000", "-maxrate", "600000", "-bufsize", "600000",
        "-pix_fmt", "yuv420p", "-color_range", "pc", "-colorspace", "bt709",
        "-color_primaries", "bt709", "-color_trc", "bt709",
        "-x265-params", X265, "-tag:v", "hvc1", str(output),
    ]


def check_protocol(data=DATA):
    """Refuse to run if the recorded CodeSCAN test command differs from ours."""
    rows = json.loads((data / "DATA.json").read_text())["rows"]
    recorded = rows[0]["encoder_command"][:-1]
    if recorded != encoder_command("x")[:-1]:
        raise RuntimeError("encoder command differs from the CodeSCAN test protocol")


def degrade(hr):
    """1920x1080 RGB -> (720p LR, aligned HR) exactly as the CodeSCAN test does:
    30 static frames, then up to 30 px upward motion; frame 45 is kept."""
    from benchmarks.super_resolution.codescan_campaign.data import frame_at

    assert hr.shape == (1080, 1920, 3), hr.shape
    background = hr[-1, 0].copy()
    with tempfile.TemporaryDirectory() as folder:
        video = Path(folder) / "encoded.mp4"
        process = subprocess.Popen(encoder_command(video), stdin=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        for i in range(60):
            process.stdin.write(frame_at(hr, background, i).tobytes())
        process.stdin.close()
        if process.wait(timeout=180):
            raise RuntimeError("ffmpeg encode failed")
        rgb = subprocess.check_output([
            "ffmpeg", "-v", "error", "-threads", "1", "-i", str(video),
            "-vf", "select=eq(n\\,45)", "-frames:v", "1",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
    return np.frombuffer(rgb, np.uint8).reshape(720, 1280, 3).copy(), frame_at(hr, background, 45)


# ---------------------------------------------------------------- planning
def design_methods(design):
    return sorted({m for q in design for a, b, _ in q["pairs"] for m in (a, b)})


def plan_design(design, scenes, controls, seed):
    """Trials for every (question, pair) plus identical-pair controls, shuffled.

    `scenes` maps id -> category. Within each question, scenes are dealt by
    rotating through categories (each category's scenes reshuffled when used
    up), so every question sees every kind of content about equally. Sides
    and the final order are random.
    """
    rng = random.Random(seed)
    by_category = defaultdict(list)
    for sid, category in sorted(scenes.items()):
        by_category[category].append(sid)
    decks = {c: [] for c in by_category}

    def deal(category):
        if not decks[category]:
            decks[category] = by_category[category][:]
            rng.shuffle(decks[category])
        return decks[category].pop()

    def dealer():
        order = list(by_category)
        while True:
            rng.shuffle(order)
            yield from order

    planned = []
    for question in design:
        categories = dealer()
        for a, b, count in question["pairs"]:
            for _ in range(count):
                planned.append(dict(question=question["id"], pair=[a, b], sample=deal(next(categories))))
    categories = dealer()
    methods = design_methods(design)
    for i in range(controls):
        m = methods[i % len(methods)] if i < len(methods) else rng.choice(methods)
        planned.append(dict(question="control", pair=[m, m], sample=deal(next(categories))))
    rng.shuffle(planned)
    for i, t in enumerate(planned, 1):
        a, b = t["pair"]
        left, right = (a, b) if rng.random() < 0.5 else (b, a)
        t.update(trial=i, left=left, right=right, seed=rng.randrange(1 << 30))
    return [dict(trial=t["trial"], question=t["question"], pair=t["pair"], sample=t["sample"],
                 left=t["left"], right=t["right"], seed=t["seed"]) for t in planned]


def choose_crop(lr, width, height, seed, candidates=24):
    """Output-space crop (x, y, w, h), even-aligned, over the most text-dense of
    several random positions so blank padding is not what gets compared."""
    rng = random.Random(seed)
    lh, lw = lr.shape[:2]
    cw, ch = min(width, 2 * lw) // 2, min(height, 2 * lh) // 2
    gray = lr.astype(np.float32).mean(axis=2)
    edges = np.abs(np.diff(gray, axis=1))[:-1] + np.abs(np.diff(gray, axis=0))[:, :-1]
    best = None
    for _ in range(candidates):
        x, y = rng.randrange(0, lw - cw + 1), rng.randrange(0, lh - ch + 1)
        score = float((edges[y : y + ch - 1, x : x + cw - 1] > 24).mean())
        if best is None or score > best[0]:
            best = (score, x, y)
    _, x, y = best
    return 2 * x, 2 * y, 2 * cw, 2 * ch


def centred_crop(lr, width, height, centre):
    """Output-space crop around a (fx, fy) fraction of the frame, clamped."""
    oh, ow = 2 * lr.shape[0], 2 * lr.shape[1]
    w, h = min(width, ow) // 2 * 2, min(height, oh) // 2 * 2
    x = min(max(0, round(centre[0] * ow - w / 2)), ow - w) // 2 * 2
    y = min(max(0, round(centre[1] * oh - h / 2)), oh - h) // 2 * 2
    return x, y, w, h


def load_scenes(scenes_path=SCENES, data=DATA, codescan=None, seed=0):
    """[{id, category, tags, lr, hr, centre|None}] ready for the test."""
    from PIL import Image

    doc = json.loads(Path(scenes_path).read_text())
    out = []
    for scene in doc["scenes"]:
        if scene.get("synthetic"):
            from benchmarks.super_resolution.blind_ab_synthetic import render

            hr = render(scene["synthetic"])
            if hashlib.sha256(hr.tobytes()).hexdigest() != scene["pixel_sha256"]:
                raise RuntimeError(f"{scene['id']}: synthetic render differs (fonts changed?)")
        else:
            hr = np.asarray(Image.open(scene["hr"]).convert("RGB"))
        lr, aligned = degrade(hr)
        out.append(dict(id=scene["id"], category=scene["category"], tags=scene["tags"],
                        origin=scene["origin"], lr=lr, hr=aligned, centre=scene["center"]))
    count = doc.get("codescan_test_samples", 0) if codescan is None else codescan
    if count:
        rows = [r for r in json.loads((data / "DATA.json").read_text())["rows"]
                if r.get("split", "test") == "test"]
        for row in random.Random(seed).sample(rows, count):
            out.append(dict(
                id=f"codescan-{row['id'][:8]}", category="code", tags=["CodeSCAN test", row.get("language")],
                origin=f"CodeSCAN test {row['id']}", centre=None,
                lr=np.asarray(Image.open(data / row["lr"]).convert("RGB")),
                hr=np.asarray(Image.open(data / row["hr"]).convert("RGB"))))
    return out


def prepare(out, design=DESIGN, controls=DEFAULT_CONTROLS, seed=None, crop=(800, 560),
            scenes=None, factory=None, device="auto"):
    """`scenes` defaults to load_scenes(); tests pass small in-memory scenes."""
    from PIL import Image

    if factory is None:
        from isharescreen.enhancement import variants

        factory = lambda key: variants.load(key, device=device)
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; choose a new directory")
    out.mkdir(parents=True, exist_ok=True)
    seed = random.SystemRandom().randrange(1 << 31) if seed is None else seed
    if scenes is None:
        check_protocol()
        scenes = load_scenes(seed=seed)
    by_id = {s["id"]: s for s in scenes}
    plan = plan_design(design, {k: v["category"] for k, v in by_id.items()}, controls, seed)
    originals = {}
    for t in plan:
        scene = by_id[t["sample"]]
        t["crop"] = (centred_crop(scene["lr"], *crop, scene["centre"]) if scene.get("centre")
                     else choose_crop(scene["lr"], *crop, t["seed"]))
        t.update(category=scene["category"], tags=scene["tags"], origin=scene.get("origin"))
        if t["sample"] not in originals:
            lh, lw = scene["lr"].shape[:2]
            originals[t["sample"]] = np.asarray(
                Image.fromarray(scene["hr"]).resize((2 * lw, 2 * lh), Image.LANCZOS))
        x, y, w, h = t["crop"]
        Image.fromarray(np.ascontiguousarray(originals[t["sample"]][y : y + h, x : x + w])).save(
            out / f"t{t['trial']:03d}-ref.png")
    jobs = defaultdict(list)  # method -> [(trial, side)]
    for t in plan:
        jobs[t["left"]].append((t, "a"))
        jobs[t["right"]].append((t, "b"))
    for method in sorted(jobs):  # one model resident at a time
        if method == ORIGINAL:
            model = lambda rgb, _s=None: None
            outputs = originals
        else:
            model, outputs = factory(method), {}
        for t, side in jobs[method]:
            if t["sample"] not in outputs:
                outputs[t["sample"]] = model(by_id[t["sample"]]["lr"])[0]
            x, y, w, h = t["crop"]
            Image.fromarray(np.ascontiguousarray(outputs[t["sample"]][y : y + h, x : x + w])).save(
                out / f"t{t['trial']:03d}-{side}.png")
        del model, outputs
    key = dict(
        schema="isharescreen_blind_ab_v2",
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        scenes=str(SCENES), seed=seed, design=[dict(q, pairs=[list(p) for p in q["pairs"]]) for q in design],
        controls=controls, methods=design_methods(design), crop_output_px=list(crop),
        protocol=("1920x1080 original -> CodeSCAN test encode (720p/600 Kbps/4:2:0 libx265, frame 45) "
                  "-> native x2 (2560x1440), 800x560 crop shown 1:1; 'original' and ref = aligned original, "
                  "Lanczos-scaled to 2560x1440; bilinear/bicubic/sharpen are the viewer's OpenCV baselines"),
        trials=[{k: v for k, v in t.items() if k != "seed"} for t in plan],
    )
    (out / "KEY.json").write_text(json.dumps(key, indent=1, ensure_ascii=False))
    return key


# ---------------------------------------------------------------- votes
class Votes:
    def __init__(self, root):
        self.root = Path(root)
        self.key = json.loads((self.root / "KEY.json").read_text())
        self.total = len(self.key["trials"])
        self.path = self.root / "votes.jsonl"
        self.lock = threading.Lock()
        self.autosave = None  # results home; set by serve()
        self.saved = None

    def read(self):
        if not self.path.exists():
            return []
        votes = {}
        for line in self.path.read_text().splitlines():
            if line.strip():
                v = json.loads(line)
                if v.get("undo"):
                    votes.pop(v["trial"], None)
                else:
                    votes[v["trial"]] = v
        return sorted(votes.values(), key=lambda v: v["at"])

    def state(self):
        done = {v["trial"] for v in self.read()}
        pending = [t["trial"] for t in self.key["trials"] if t["trial"] not in done]
        return dict(total=self.total, done=len(done), next=pending[0] if pending else None)

    def _append(self, record):
        with self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")

    def vote(self, trial, choice, ms=None):
        if choice not in CHOICES:
            raise ValueError(f"choice must be one of {CHOICES}")
        with self.lock:
            if trial != self.state()["next"]:
                raise ValueError("vote for the current trial only")
            self._append(dict(trial=trial, choice=choice, ms=ms, at=time.time()))
            state = self.state()
        if state["next"] is None and self.autosave:
            self.saved = str(save(self.root, self.autosave))
        return state

    def undo(self):
        with self.lock:
            votes = self.read()
            if votes:
                self._append(dict(trial=votes[-1]["trial"], undo=True, at=time.time()))
            state = self.state()
        if self.saved and self.autosave:  # keep saved evidence in step with an undo
            self.saved = str(save(self.root, self.autosave))
        return state


# ---------------------------------------------------------------- report
def sign_test(x, y):
    """Two-sided exact binomial p for x vs y decisive outcomes (ties excluded)."""
    n = x + y
    if n == 0:
        return 1.0
    k = min(x, y)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def _verdict(a, b, wins_a, same, wins_b, p):
    if wins_a + wins_b == 0:
        return "no difference seen (all ties)"
    if p < 0.05:
        return f"{a if wins_a > wins_b else b} preferred (p={p:.3g})"
    return f"no clear difference (p={p:.2f})"


def report(root):
    """Per-question results of a prepared run (KEY schema isharescreen_blind_ab_v2)."""
    votes = Votes(root)
    key = votes.key
    trials = {t["trial"]: t for t in key["trials"]}
    titles = {q["id"]: q["title"] for q in key.get("design", [])}
    order = [q["id"] for q in key.get("design", [])]
    groups = defaultdict(lambda: defaultdict(lambda: dict(a_better=0, same=0, b_better=0, by_category=defaultdict(lambda: [0, 0, 0]))))
    controls = dict(n=0, same=0)
    sides = dict(left=0, same=0, right=0)
    rows = []
    for v in votes.read():
        t = trials[v["trial"]]
        left, right, choice = t["left"], t["right"], v["choice"]
        sides[choice] += 1
        rows.append(dict(trial=t["trial"], question=t["question"], scene=t["sample"],
                         category=t.get("category"), tags=t.get("tags"), left=left, right=right,
                         choice=choice, ms=v.get("ms")))
        if left == right:
            controls["n"] += 1
            controls["same"] += choice == "same"
            continue
        a, b = t["pair"]
        winner = {"left": left, "right": right}.get(choice)
        slot = "same" if winner is None else ("a_better" if winner == a else "b_better")
        cell = groups[t["question"]][(a, b)]
        cell[slot] += 1
        cell["by_category"][t.get("category") or "?"][("a_better", "same", "b_better").index(slot)] += 1
    questions = []
    for qid in order + sorted(set(groups) - set(order)):
        pairs = []
        for (a, b), c in groups[qid].items():
            p = sign_test(c["a_better"], c["b_better"])
            pairs.append(dict(a=a, b=b, a_better=c["a_better"], same=c["same"], b_better=c["b_better"],
                              n=c["a_better"] + c["same"] + c["b_better"], p=round(p, 4),
                              verdict=_verdict(a, b, c["a_better"], c["same"], c["b_better"], p),
                              by_category={k: dict(a_better=x, same=s_, b_better=y)
                                           for k, (x, s_, y) in sorted(c["by_category"].items())}))
        total = [sum(x[k] for x in pairs) for k in ("a_better", "same", "b_better")]
        p_all = sign_test(total[0], total[2])
        questions.append(dict(id=qid, title=titles.get(qid, qid), pairs=pairs,
                              total=dict(a_better=total[0], same=total[1], b_better=total[2], p=round(p_all, 6)),
                              note="A is the first method of each pair"))
    ms = sorted(r["ms"] for r in rows if r.get("ms"))
    return dict(
        complete=votes.state()["next"] is None, votes=len(rows), total=votes.total,
        run=Path(root).name,
        rater=(Path(root) / "RATER").read_text().strip() if (Path(root) / "RATER").exists() else None,
        created=key.get("created"), protocol=key.get("protocol"),
        questions=questions, controls=controls, sides=sides,
        median_seconds=round(ms[len(ms) // 2] / 1000, 1) if ms else None,
        trials=rows,
        note=("Sign test: two-sided exact binomial over decisive votes (ties excluded), one rater. "
              "p < 0.05 is reported as a preference; otherwise 'no clear difference' is not proof of equality."),
    )


def markdown(result):
    lines = [f"# Blind preference test: {result['run']}", "",
             f"Rater: {result.get('rater') or 'unrecorded'}. "
             f"{result['votes']}/{result['total']} votes; controls answered 'same' "
             f"{result['controls']['same']}/{result['controls']['n']}; left/same/right "
             f"{result['sides']['left']}/{result['sides']['same']}/{result['sides']['right']}; "
             f"median {result['median_seconds']} s per trial.", "", result["protocol"] or "", ""]
    for q in result["questions"]:
        lines += [f"## {q['id']} — {q['title']}", "",
                  "| A | B | A better | same | B better | p | verdict |", "|---|---|---|---|---|---|---|"]
        for p in q["pairs"]:
            lines.append(f"| {p['a']} | {p['b']} | {p['a_better']} | {p['same']} | {p['b_better']} | "
                         f"{p['p']:.3g} | {p['verdict']} |")
        lines.append("")
    lines += [result["note"], ""]
    return "\n".join(lines)


RESULTS_HOME = Path("results/evidence/human-preference")


def save(root, home=RESULTS_HOME, rater=None):
    """Write RESULTS.json/.md in the run and copy the small, tracked evidence
    (KEY, votes, results; not the images) to results/evidence/human-preference."""
    import shutil

    root = Path(root)
    if rater:  # who voted, kept with the run so later saves keep it
        (root / "RATER").write_text(rater + "\n")
    result = report(root)
    (root / "RESULTS.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    (root / "RESULTS.md").write_text(markdown(result))
    dest = Path(home) / root.name
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("KEY.json", "votes.jsonl", "RESULTS.json", "RESULTS.md", "RATER"):
        if (root / name).exists():
            shutil.copy2(root / name, dest / name)
    return dest


# ---------------------------------------------------------------- server
PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>SR blind test</title>
<style>
 body{margin:0;background:#5f6368;color:#f1f3f4;font:14px system-ui,sans-serif}
 header{display:flex;gap:16px;align-items:center;padding:10px 16px;background:#3c4043}
 #pair{display:flex;gap:12px;justify-content:center;padding:14px;visibility:hidden}
 figure{margin:0;text-align:center} figcaption{padding:4px;font-weight:600}
 img{display:block;image-rendering:pixelated;outline:1px solid #202124}
 #buttons{display:flex;gap:12px;justify-content:center;padding:6px}
 button{font:15px system-ui;padding:10px 22px;border-radius:6px;border:0;cursor:pointer}
 .vote{background:#e8eaed} .vote:hover{background:#fff} #undo{background:#9aa0a6}
 table{border-collapse:collapse;margin:12px auto;background:#3c4043} td,th{padding:4px 10px;border:1px solid #5f6368}
 #report{padding:0 16px 40px} .muted{color:#bdc1c6}
</style>
<header><b>超分辨率单盲测试</b><span id="progress"></span>
 <span class="muted">只看画质：哪边更清楚、更像原文？键盘 ← 左 · ↓ 一样 · → 右 · Backspace 撤销</span></header>
<div id="pair"><figure><figcaption>左 A</figcaption><img id="a"></figure>
<figure><figcaption>右 B</figcaption><img id="b"></figure></div>
<div id="buttons">
 <button class="vote" data-c="left">← 左边更好</button>
 <button class="vote" data-c="same">↓ 一样好</button>
 <button class="vote" data-c="right">右边更好 →</button>
 <button id="undo">撤销上一个</button></div>
<div id="report"></div>
<script>
let state=null, shown=0, busy=false;
const $=id=>document.getElementById(id);
function fit(img){img.style.width=(img.naturalWidth/devicePixelRatio)+'px';}
async function load(){
  state=await (await fetch('/api/state')).json();
  $('progress').textContent=`${state.done} / ${state.total}`;
  if(state.next===null){ $('pair').style.display='none'; $('buttons').style.display='none'; return showReport(); }
  $('pair').style.visibility='hidden';
  const n=String(state.next).padStart(3,'0'), a=$('a'), b=$('b');
  await Promise.all([[a,'a'],[b,'b']].map(([img,s])=>new Promise(r=>{img.onload=()=>{fit(img);r()};img.src=`/img/t${n}-${s}.png`;})));
  $('pair').style.visibility='visible'; shown=performance.now(); busy=false;
}
async function vote(c){
  if(busy||!state||state.next===null) return; busy=true;
  await fetch('/api/vote',{method:'POST',body:JSON.stringify({trial:state.next,choice:c,ms:Math.round(performance.now()-shown)})});
  load();
}
async function undo(){ if(busy) return; busy=true; await fetch('/api/undo',{method:'POST'}); $('pair').style.display='flex'; $('buttons').style.display='flex'; $('report').innerHTML=''; load(); }
document.querySelectorAll('.vote').forEach(b=>b.onclick=()=>vote(b.dataset.c));
$('undo').onclick=undo;
addEventListener('keydown',e=>{const c={ArrowLeft:'left',ArrowDown:'same',ArrowRight:'right'}[e.key];
  if(c){e.preventDefault();vote(c);} else if(e.key==='Backspace'){e.preventDefault();undo();}});
const esc=s=>String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
async function showReport(){
  const r=await (await fetch('/api/report')).json();
  const short=m=>String(m).replace(/^ft-/,'').replace(/-codescan-epoch-\\d+$/,' (微调)');
  let h=`<h2>结果（${r.votes} 票，已保存${r.saved?'到 '+esc(r.saved):''}）</h2>
  <p>对照题（两边完全相同）：${r.controls.n} 题里选“一样好” ${r.controls.same} 次。左/一样/右：${r.sides.left}/${r.sides.same}/${r.sides.right}。每题用时中位数 ${r.median_seconds} 秒。</p>`;
  for(const q of r.questions){
    h+=`<h3>${esc(q.id)} · ${esc(q.title)}</h3><table><tr><th>A</th><th>B</th><th>A 更好</th><th>一样</th><th>B 更好</th><th>p</th><th>结论</th></tr>`;
    for(const p of q.pairs) h+=`<tr><td>${esc(short(p.a))}</td><td>${esc(short(p.b))}</td><td>${p.a_better}</td><td>${p.same}</td><td>${p.b_better}</td><td>${p.p.toPrecision(2)}</td><td>${esc(p.verdict)}</td></tr>`;
    if(q.pairs.length>1) h+=`<tr><td colspan="2"><b>合计</b></td><td>${q.total.a_better}</td><td>${q.total.same}</td><td>${q.total.b_better}</td><td>${q.total.p.toPrecision(2)}</td><td></td></tr>`;
    h+='</table>';
  }
  h+=`<p class="muted">${esc(r.note)}</p><h3>每一题</h3><table><tr><th>#</th><th>问题</th><th>场景</th><th>类别</th><th>左</th><th>右</th><th>你的选择</th><th>用时</th><th>对照</th></tr>`;
  for(const t of r.trials){const n=String(t.trial).padStart(3,'0'); h+=`<tr><td>${t.trial}</td><td>${esc(t.question)}</td><td>${esc(t.scene)}</td><td>${esc(t.category)}</td><td>${esc(short(t.left))}</td><td>${esc(short(t.right))}</td><td>${t.choice}</td><td>${t.ms!=null?(t.ms/1000).toFixed(1)+' s':''}</td><td><a href="/ref/t${n}-ref.png" target="_blank">原图</a> · <a href="/img/t${n}-a.png" target="_blank">左</a> · <a href="/img/t${n}-b.png" target="_blank">右</a></td></tr>`;}
  $('report').innerHTML=h+'</table>';
}
load();
</script></html>"""


def make_handler(votes):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body, kind="application/json", status=200):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                return self._send(PAGE, "text/html; charset=utf-8")
            if self.path == "/api/state":
                return self._send(votes.state())
            if self.path == "/api/report":
                if votes.state()["next"] is not None:
                    return self._send({"error": "finish every trial first"}, status=403)
                return self._send(dict(report(votes.root), saved=votes.saved))
            if self.path.startswith("/ref/"):
                name = self.path.removeprefix("/ref/")
                if votes.state()["next"] is None and REFERENCE.match(name) and (votes.root / name).exists():
                    return self._send((votes.root / name).read_bytes(), "image/png")
                return self._send({"error": "originals are shown after the last vote"}, status=403)
            name = self.path.removeprefix("/img/")
            if self.path.startswith("/img/") and IMAGE.match(name) and (votes.root / name).exists():
                return self._send((votes.root / name).read_bytes(), "image/png")
            self._send({"error": "not found"}, status=404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            try:
                if self.path == "/api/vote":
                    return self._send(votes.vote(int(body["trial"]), body["choice"], body.get("ms")))
                if self.path == "/api/undo":
                    return self._send(votes.undo())
            except (KeyError, ValueError) as error:
                return self._send({"error": str(error)}, status=400)
            self._send({"error": "not found"}, status=404)

    return Handler


def serve(root, port=8765, host="127.0.0.1", results_home=RESULTS_HOME):
    votes = Votes(root)
    votes.autosave = results_home
    server = ThreadingHTTPServer((host, port), make_handler(votes))
    print(f"Blind test: http://{host}:{server.server_address[1]}/  ({votes.state()['done']}/{votes.total} done)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return server


KIT_README = """Blind image-quality test
=======================

Windows: double-click START.bat (needs Python 3.9+ from python.org or the
Microsoft Store; tick "Add python to PATH" when installing).
macOS/Linux: run  python3 blind_test.py  in this folder.

A browser page opens. Enter your name, then for each pair press
  Left arrow  = left looks better
  Down arrow  = same / can't tell
  Right arrow = right looks better
  Backspace   = undo
There are {total} pairs (about {minutes} minutes). Progress is saved: you can
close everything and start again later to continue.

When finished, a file named blind-test-result-...json appears in this folder.
Please send that file back. Keep the browser at 100% zoom.

----
画质盲测：Windows 双击 START.bat（需要安装 Python 3.9 以上）。在网页里输入名字，
每题按 ← 左边好、↓ 一样、→ 右边好，Backspace 撤销。共 {total} 题，约 {minutes} 分钟，
进度会自动保存。完成后本文件夹会出现 blind-test-result-...json，请把它发回。
"""

START_BAT = """@echo off
cd /d "%~dp0"
where py >nul 2>nul && (py -3 blind_test.py & goto :end)
where python >nul 2>nul && (python blind_test.py & goto :end)
echo Python 3 was not found. Install it from https://www.python.org/downloads/ and tick "Add python to PATH".
:end
pause
"""


def export_kit(root, out):
    """Zip the voting kit for an external rater: trial images, the standalone
    voting script and launch files. KEY.json, originals and results stay out."""
    import zipfile

    root, out = Path(root), Path(out)
    key_bytes = (root / "KEY.json").read_bytes()
    total = len(json.loads(key_bytes)["trials"])
    kit = dict(run=root.name, key_sha256=hashlib.sha256(key_bytes).hexdigest(), total=total)
    folder = f"blind-test-{root.name}"
    images = sorted(p for p in root.glob("t*-[ab].png") if IMAGE.match(p.name))
    if len(images) != 2 * total:
        raise RuntimeError(f"expected {2 * total} trial images, found {len(images)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:  # PNGs are already compressed
        z.write(Path(__file__).with_name("blind_ab_kit.py"), f"{folder}/blind_test.py")
        z.writestr(f"{folder}/kit.json", json.dumps(kit, indent=1))
        z.writestr(f"{folder}/README.txt", KIT_README.format(total=total, minutes=round(total * 7.5 / 60)).replace("\n", "\r\n"))
        z.writestr(f"{folder}/START.bat", START_BAT.replace("\n", "\r\n"))
        for image in images:
            z.write(image, f"{folder}/images/{image.name}")
    return out, kit


def ingest(root, result_path, home=RESULTS_HOME):
    """Score an external rater's result JSON against this run's KEY.json.
    Creates <experiments>/<run>-<rater>/ (KEY + votes, no images) and saves
    results to <home>/<run>-<rater>/."""
    import shutil

    root = Path(root)
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    key_bytes = (root / "KEY.json").read_bytes()
    if result.get("schema") != "isharescreen_blind_ab_votes_v1":
        raise ValueError("not a blind test result file")
    # The KEY hash identifies the test; the run name in a kit may predate a rename.
    if result["key_sha256"] != hashlib.sha256(key_bytes).hexdigest():
        raise ValueError("result belongs to a different run or key")
    trials = len(json.loads(key_bytes)["trials"])
    if sorted(v["trial"] for v in result["votes"]) != list(range(1, trials + 1)):
        raise ValueError("result is incomplete")
    rater = re.sub(r"[^A-Za-z0-9_-]+", "-", result.get("rater") or "rater").strip("-") or "rater"
    target = root.parent / f"{root.name}-{rater}"
    target.mkdir(exist_ok=True)
    shutil.copy2(root / "KEY.json", target / "KEY.json")
    with (target / "votes.jsonl").open("w") as f:
        for v in sorted(result["votes"], key=lambda v: v["at"]):
            f.write(json.dumps(dict(trial=v["trial"], choice=v["choice"], ms=v.get("ms"), at=v["at"])) + "\n")
    (target / "SOURCE.json").write_text(json.dumps(
        {k: result[k] for k in ("rater", "display", "completed", "system") if k in result}, indent=1, ensure_ascii=False))
    dest = save(target, home, rater=result.get("rater"))
    shutil.copy2(target / "SOURCE.json", dest / "SOURCE.json")
    shutil.copy2(result_path, dest / "submitted.json")
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="generate a new randomized blind test")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--controls", type=int, default=DEFAULT_CONTROLS, help="identical-pair control trials")
    p.add_argument("--seed", type=int)
    p.add_argument("--crop", type=int, nargs=2, default=(800, 560), metavar=("W", "H"),
                   help="crop size in 2560x1440 output pixels, shown 1:1")
    p.add_argument("--device", default="auto")
    s = sub.add_parser("serve", help="run the voting page on localhost")
    s.add_argument("root", type=Path)
    s.add_argument("--port", type=int, default=8765)
    r = sub.add_parser("report", help="print the unblinded result as JSON")
    r.add_argument("root", type=Path)
    r.add_argument("--save", action="store_true", help=f"also write RESULTS.* and copy to {RESULTS_HOME}")
    r.add_argument("--rater", help="who voted (stored with the run)")
    k = sub.add_parser("export-kit", help="zip images + standalone voting script for an external rater")
    k.add_argument("root", type=Path)
    k.add_argument("--out", type=Path, required=True)
    g = sub.add_parser("ingest", help="score an external rater's result JSON")
    g.add_argument("root", type=Path)
    g.add_argument("result", type=Path)
    args = parser.parse_args(argv)
    if args.command == "export-kit":
        out, kit = export_kit(args.root, args.out)
        print(f"Kit for {kit['total']} trials written to {out}")
        return
    if args.command == "ingest":
        dest = ingest(args.root, args.result)
        print(f"Saved to {dest}")
        print((dest / "RESULTS.md").read_text())
        return
    if args.command == "prepare":
        key = prepare(args.out, controls=args.controls, seed=args.seed, crop=tuple(args.crop),
                      device=args.device)
        print(f"Prepared {len(key['trials'])} trials in {args.out} (seed {key['seed']})")
    elif args.command == "serve":
        serve(args.root, args.port)
    else:
        if args.save:
            print(f"Saved to {save(args.root, rater=args.rater)}")
        print(markdown(report(args.root)))


if __name__ == "__main__":
    main()
