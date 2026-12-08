"""Default sharpening follows magnification (1x host on a Retina window)."""
import pytest

gpu = pytest.importorskip("isharescreen.frontend.desktop.gpu")


class _R:
    _effective_sharpen = gpu.Renderer._effective_sharpen

    def __init__(self, sharpen):
        self._sharpen = sharpen


def test_unset_env_means_auto(monkeypatch):
    monkeypatch.delenv("ISS_SHARPEN", raising=False)
    assert gpu._sharpen_amount() is None


def test_explicit_env_values_are_kept(monkeypatch):
    monkeypatch.setenv("ISS_SHARPEN", "0")
    assert gpu._sharpen_amount() == 0.0
    monkeypatch.setenv("ISS_SHARPEN", "0.6")
    assert gpu._sharpen_amount() == pytest.approx(0.6)


def test_auto_on_for_100_percent_host_on_retina():
    # 1368x870 host canvas in a 2736x1740 Retina surface (2x).
    assert _R(None)._effective_sharpen(2736, 1740, 1368, 870) == pytest.approx(0.3)


@pytest.mark.parametrize("target", [(2736, 1740), (2000, 1272), (1368, 870)])
def test_auto_off_at_1to1_slight_stretch_or_downscale(target):
    assert _R(None)._effective_sharpen(*target, 2736, 1740) == 0.0


def test_explicit_value_overrides_auto():
    assert _R(0.0)._effective_sharpen(2736, 1740, 1368, 870) == 0.0
    assert _R(0.5)._effective_sharpen(2736, 1740, 2736, 1740) == 0.5
