"""Blind A/B preference test: balanced plan, blindness and unblinded report."""
import json
import threading
import urllib.error
import urllib.request

import numpy as np
from PIL import Image
import pytest

from benchmarks.super_resolution import blind_ab

DESIGN = (
    dict(id="Q1", title="fine-tuned vs pretrained", pairs=[("ft-edsr-codescan-epoch-25", "edsr", 4)]),
    dict(id="Q5", title="vs original", pairs=[("ft-edsr-codescan-epoch-25", "original", 3)]),
)
METHODS = ("ft-edsr-codescan-epoch-25", "edsr")


@pytest.fixture
def prepared(tmp_path):
    rng = np.random.default_rng(0)
    scenes = [dict(id=f"s{i}", category="code" if i % 2 else "pdf", tags=[], origin="synthetic",
                   lr=rng.integers(0, 255, (72, 128, 3), dtype=np.uint8),
                   hr=np.full((108, 192, 3), 250, np.uint8),
                   centre=(0.5, 0.5) if i % 3 else None)
              for i in range(6)]
    marks = {m: i * 40 for i, m in enumerate(METHODS)}

    def factory(key):  # each method paints a recognisable constant
        return lambda rgb: (np.full((rgb.shape[0] * 2, rgb.shape[1] * 2, 3), marks[key], np.uint8), {})

    root = tmp_path / "run"
    key = blind_ab.prepare(root, design=DESIGN, controls=3, seed=7, crop=(64, 48),
                           scenes=scenes, factory=factory)
    marks["original"] = 250
    return root, key, marks


def test_default_design_answers_each_question_with_enough_trials():
    ids = [q["id"] for q in blind_ab.DESIGN]
    assert ids == ["Q1", "Q2", "Q3", "Q4", "Q5"]
    q1 = {a: n for a, b, n in blind_ab.DESIGN[0]["pairs"]}
    assert all(blind_ab.PRETRAINED[m] in [b for _, b, _ in blind_ab.DESIGN[0]["pairs"]] for m in blind_ab.FT)
    assert min(q1.values()) >= 8 and q1[blind_ab.FT["rt4ksr"]] == 16
    total = sum(n for q in blind_ab.DESIGN for *_, n in q["pairs"]) + blind_ab.DEFAULT_CONTROLS
    assert 120 <= total <= 160


def test_plan_balances_categories_within_each_question_and_adds_controls():
    scenes = {f"{c}{i}": c for c in "abcd" for i in range(3)}
    design = (dict(id="Q", title="", pairs=[("x", "y", 8), ("x", "z", 8)]),)
    plan = blind_ab.plan_design(design, scenes, 4, 1)
    assert len(plan) == 20 and [t["trial"] for t in plan] == list(range(1, 21))
    q = [t for t in plan if t["question"] == "Q"]
    per_category = {c: sum(scenes[t["sample"]] == c for t in q) for c in "abcd"}
    assert set(per_category.values()) == {4}
    controls = [t for t in plan if t["question"] == "control"]
    assert len(controls) == 4 and all(t["left"] == t["right"] for t in controls)
    assert all({t["left"], t["right"]} == set(t["pair"]) for t in q)
    assert 2 <= sum(t["left"] == t["pair"][0] for t in q) <= 14   # sides are randomised


def test_sign_test():
    assert blind_ab.sign_test(0, 0) == 1.0
    assert blind_ab.sign_test(10, 0) == pytest.approx(2 / 1024)
    assert blind_ab.sign_test(3, 3) == 1.0


def test_centred_crop_is_clamped_and_even():
    lr = np.zeros((720, 1280, 3), np.uint8)
    assert blind_ab.centred_crop(lr, 800, 560, (0.5, 0.5)) == (880, 440, 800, 560)
    assert blind_ab.centred_crop(lr, 800, 560, (0.0, 1.0)) == (0, 880, 800, 560)


def test_images_hold_the_planned_method_and_names_reveal_nothing(prepared):
    root, key, marks = prepared
    files = sorted(p.name for p in root.glob("t*-[ab].png"))
    assert len(files) == 20 and all(blind_ab.IMAGE.match(f) for f in files)
    assert len(list(root.glob("t*-ref.png"))) == 10
    for t in key["trials"]:
        for side, method in (("a", t["left"]), ("b", t["right"])):
            image = np.asarray(Image.open(root / f"t{t['trial']:03d}-{side}.png"))
            assert image.shape == (48, 64, 3) and (image == marks[method]).all()


def test_server_stays_blind_then_saves_results(prepared, tmp_path):
    root, key, _ = prepared
    votes = blind_ab.Votes(root)
    votes.autosave = tmp_path / "evidence"
    server = blind_ab.ThreadingHTTPServer(("127.0.0.1", 0), blind_ab.make_handler(votes))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(path, body=None):
        request = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode())
        with urllib.request.urlopen(request) as response:
            return response.read()

    try:
        page = call("/").decode()
        state = json.loads(call("/api/state"))
        assert state == dict(total=10, done=0, next=1)
        for m in METHODS + ("original",):
            assert m not in page and m not in json.dumps(state)
        with pytest.raises(urllib.error.HTTPError) as early:
            call("/api/report")
        assert early.value.code == 403
        with pytest.raises(urllib.error.HTTPError):
            call("/img/../KEY.json")
        with pytest.raises(urllib.error.HTTPError) as hidden:
            call("/ref/t001-ref.png")
        assert hidden.value.code == 403
        with pytest.raises(urllib.error.HTTPError):
            call("/api/vote", dict(trial=2, choice="left"))
        trials = {t["trial"]: t for t in key["trials"]}
        for i in range(1, 11):   # always prefer the fine-tuned side when shown
            t = trials[i]
            choice = ("left" if t["left"] == METHODS[0] else "right") if t["left"] != t["right"] else "same"
            state = json.loads(call("/api/vote", dict(trial=i, choice=choice, ms=500)))
        assert state["next"] is None
        result = json.loads(call("/api/report"))
        assert call("/ref/t001-ref.png")[:4] == b"\x89PNG"
    finally:
        server.shutdown()
    q1 = next(q for q in result["questions"] if q["id"] == "Q1")
    assert q1["pairs"][0]["a_better"] == 4 and q1["pairs"][0]["b_better"] == 0
    assert result["controls"] == dict(n=3, same=3)
    saved = tmp_path / "evidence" / root.name
    assert {p.name for p in saved.iterdir()} == {"KEY.json", "votes.jsonl", "RESULTS.json", "RESULTS.md"}
    blind_ab.save(root, tmp_path / "evidence", rater="tester")
    assert json.loads((saved / "RESULTS.json").read_text())["rater"] == "tester"
    assert (saved / "RATER").read_text().strip() == "tester"
    assert "Q1" in (saved / "RESULTS.md").read_text() and not list(saved.glob("*.png"))


def test_degradation_matches_the_codescan_test_protocol():
    if not (blind_ab.DATA / "DATA.json").exists():
        pytest.skip("CodeSCAN test pairs not on this machine")
    blind_ab.check_protocol()
    row = json.loads((blind_ab.DATA / "DATA.json").read_text())["rows"][0]
    # Re-encoding the original screenshot must reproduce the published input.
    from benchmarks.super_resolution.codescan_campaign.data import frame_at
    hr45 = np.asarray(Image.open(blind_ab.DATA / row["hr"]).convert("RGB"))
    shift = 16  # frame 45 is shifted up 16 px; rebuild frame 0 from the kept rows
    canvas = np.empty_like(hr45)
    canvas[shift:] = hr45[:-shift]
    canvas[:shift] = hr45[0]
    background = hr45[-1, 0]
    assert (frame_at(canvas, background, 45)[: 1080 - shift] == hr45[: 1080 - shift]).all()
    lr, aligned = blind_ab.degrade(canvas)
    assert lr.shape == (720, 1280, 3) and aligned.shape == (1080, 1920, 3)


def test_scene_manifest_points_at_unchanged_originals():
    import hashlib
    from pathlib import Path
    doc = json.loads(blind_ab.SCENES.read_text())
    assert len(doc["scenes"]) >= 30 and len({s["category"] for s in doc["scenes"]}) >= 6
    for scene in doc["scenes"]:
        assert 0 <= scene["center"][0] <= 1 and 0 <= scene["center"][1] <= 1
        if scene.get("synthetic"):
            from benchmarks.super_resolution.blind_ab_synthetic import FONTS, render
            if all(Path(f).exists() for f in FONTS.values()):
                pixels = render(scene["synthetic"]).tobytes()
                assert hashlib.sha256(pixels).hexdigest() == scene["pixel_sha256"], scene["id"]
            continue
        path = Path(scene["hr"])
        if path.exists():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == scene["hr_sha256"], scene["id"]


def test_external_kit_hides_answers_and_its_result_can_be_ingested(prepared, tmp_path):
    import os
    import subprocess
    import sys
    import time
    import zipfile

    root, key, _ = prepared
    zip_path, kit = blind_ab.export_kit(root, tmp_path / "kit.zip")
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        z.extractall(tmp_path / "unzipped")
    assert not any(n.endswith(("KEY.json", "-ref.png", "votes.jsonl")) for n in names)
    assert sum(n.endswith(".png") for n in names) == 20
    folder = tmp_path / "unzipped" / f"blind-test-{root.name}"
    leaked = (folder / "blind_test.py").read_text() + (folder / "kit.json").read_text()
    assert not any(m in leaked for m in METHODS + ("original",))

    env = dict(os.environ, BROWSER="true")
    process = subprocess.Popen([sys.executable, "-I", "blind_test.py"], cwd=folder, env=env,
                               stdout=subprocess.PIPE, text=True)
    try:
        line = process.stdout.readline()
        base = line.split("running at ")[1].split()[0].rstrip("/")

        def call(path, body=None):
            data = None if body is None else json.dumps(body).encode()
            with urllib.request.urlopen(urllib.request.Request(base + path, data=data)) as r:
                return r.read()

        assert json.loads(call("/api/state"))["rater"] is None
        call("/api/rater", dict(name="Partner A", display=dict(dpr=1.5)))
        assert call("/img/t001-a.png")[:4] == b"\x89PNG"
        trials = {t["trial"]: t for t in key["trials"]}
        for i in range(1, 11):
            t = trials[i]
            choice = "same" if t["left"] == t["right"] else ("left" if t["left"] == METHODS[0] else "right")
            state = json.loads(call("/api/vote", dict(trial=i, choice=choice, ms=900)))
        assert state["next"] is None and state["result"].endswith("Partner-A.json")
        for _ in range(50):
            if (folder / state["result"]).exists():
                break
            time.sleep(0.05)
    finally:
        process.terminate()
        process.wait(timeout=5)
    result_file = folder / state["result"]
    submitted = json.loads(result_file.read_text())
    assert submitted["rater"] == "Partner A" and len(submitted["votes"]) == 10
    assert not any(m in result_file.read_text() for m in METHODS)

    dest = blind_ab.ingest(root, result_file, home=tmp_path / "evidence")
    assert dest.name == f"{root.name}-Partner-A"
    result = json.loads((dest / "RESULTS.json").read_text())
    assert result["rater"] == "Partner A"
    q1 = next(q for q in result["questions"] if q["id"] == "Q1")
    assert q1["pairs"][0]["a_better"] == 4 and result["controls"] == dict(n=3, same=3)
    with pytest.raises(ValueError):
        tampered = dict(submitted, votes=submitted["votes"][:-1])
        (tmp_path / "bad.json").write_text(json.dumps(tampered))
        blind_ab.ingest(root, tmp_path / "bad.json", home=tmp_path / "evidence")
