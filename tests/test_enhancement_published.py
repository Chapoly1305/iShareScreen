"""Published CodeSCAN checkpoints install as hash-bound live bundles."""
import json
from types import SimpleNamespace

import pytest

from isharescreen.enhancement import candidates, models, variants


@pytest.fixture
def published(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from benchmarks.super_resolution import export_live
    official = {"edsr": "1" * 64, "plainusr": "2" * 64}

    class Adapter:
        def __init__(self, key, device="auto", home=None, precision="fp32"):
            self.key, self.device = key, "cpu"
            self.model = torch.nn.Conv2d(3, 3, 1).eval().requires_grad_(False)
            self.provenance = dict(checkpoint_sha256=official[key], device="cpu")

    monkeypatch.setattr(models, "Upscaler", Adapter)
    monkeypatch.setattr(candidates, "TorchUpscaler", Adapter)
    home, weights = tmp_path / "assets", tmp_path / "checkpoints"
    weights.mkdir()
    entries = []
    for key, epoch in (("edsr", 25), ("plainusr", 30)):
        state = {k: v + 0.5 for k, v in Adapter(key).model.state_dict().items()}
        torch.save(dict(binding="x", epoch=epoch, state_dict=state, mac_psnr=1.0), weights / f"{key}.pt")
        entries.append(dict(model=key, epoch=epoch, sha256=models.sha256(weights / f"{key}.pt"),
                            official_sha256=official[key]))
    plan = tmp_path / "PLAN.json"
    plan.write_text(json.dumps(dict(schema="codescan_test_v1", frozen_before_test_inference=True, models=entries)))
    return SimpleNamespace(export=export_live.export_published, plan=plan, weights=weights,
                           home=home, official=official, torch=torch)


@pytest.mark.parametrize("key,epoch", [("edsr", 25), ("plainusr", 30)])
def test_install_and_load_published_weights(published, key, epoch):
    p = published
    folder = p.export(p.plan, p.weights, p.home, key)
    assert folder.name == f"{key}-codescan-epoch-{epoch}"
    spec = variants.read_bundle(folder)
    assert spec["plan_sha256"] == models.sha256(p.plan) and spec["epoch"] == epoch
    assert p.export(p.plan, p.weights, p.home, key) == folder  # idempotent
    adapter = variants.load(f"ft-{folder.name}", device="cpu", home=p.home)
    expected = p.torch.load(p.weights / f"{key}.pt", weights_only=True)["state_dict"]
    assert all(p.torch.equal(v, adapter.model.state_dict()[k]) for k, v in expected.items())
    assert adapter.provenance["variant"] == "fine-tuned" and "CodeSCAN, epoch" in adapter.provenance["label"]


def test_changed_source_or_official_initializer_is_rejected(published):
    p = published
    p.torch.save(dict(epoch=25, state_dict={}), p.weights / "edsr.pt")
    with pytest.raises(ValueError, match="differs from the published checkpoint"):
        p.export(p.plan, p.weights, p.home, "edsr")
    p.official["plainusr"] = "3" * 64
    with pytest.raises(ValueError, match="official initializer"):
        p.export(p.plan, p.weights, p.home, "plainusr")
    assert not (p.home / "fine-tuned").exists()


def test_published_option_follows_its_official_model(published, monkeypatch):
    p = published
    p.export(p.plan, p.weights, p.home, "plainusr")
    monkeypatch.setattr(variants.models, "availability", lambda home: [])
    monkeypatch.setattr(variants.coreml, "availability", lambda home, *a: dict(id="quicksrnet", available=False, reason="x"))
    monkeypatch.setattr(variants.candidates, "availability", lambda home: [
        dict(id="plainusr", available=False, reason="official missing"),
        dict(id="quicksrnet-torch", available=True, reason="")])
    option = next(o for o in variants.availability(p.home) if o["id"] == "ft-plainusr-codescan-epoch-30")
    assert not option["available"] and option["reason"] == "official missing"
