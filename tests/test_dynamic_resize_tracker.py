"""Dynamic-resolution resize tracking (issue #21: blurry after resize)."""

from isharescreen.frontend.desktop.app import _ResizeTracker


def test_resize_during_in_flight_request_is_still_requested():
    # Replays the issue #21 log: the user pauses at 1610x997 (requested),
    # keeps dragging to 1680x1050 before the host replies. The host reply
    # for 1610x996 must not swallow the final size, or the old canvas stays
    # stretched into the bigger window.
    t = _ResizeTracker(1368, 870)
    assert t.poll(1610, 997, 0.0) is None          # debounce starts
    assert t.poll(1610, 997, 0.6) == (1610, 996)   # first request
    assert t.poll(1680, 1050, 1.9) is None         # newer size, debouncing
    assert t.poll(1680, 1050, 2.5) is None         # interval floor not met
    assert t.poll(1680, 1050, 3.1) == (1680, 1050)  # final size requested
    assert t.poll(1680, 1050, 10.0) is None        # then stable


def test_stable_window_never_refires():
    t = _ResizeTracker(1280, 800)
    assert t.poll(1600, 1000, 0.0) is None
    assert t.poll(1600, 1000, 0.6) == (1600, 1000)
    for now in (3.0, 6.0, 30.0):
        assert t.poll(1600, 1000, now) is None


def test_sub_threshold_jitter_is_ignored():
    t = _ResizeTracker(1280, 800)
    assert t.poll(1300, 810, 0.0) is None
    assert t.poll(1300, 810, 5.0) is None


def test_debounce_restarts_while_dragging():
    t = _ResizeTracker(1280, 800)
    assert t.poll(1400, 900, 0.0) is None
    assert t.poll(1500, 950, 0.4) is None
    assert t.poll(1500, 950, 0.8) is None          # only 0.4s at this size
    assert t.poll(1500, 950, 0.9) == (1500, 950)


def test_minimized_window_is_ignored():
    t = _ResizeTracker(1280, 800)
    assert t.poll(0, 0, 0.0) is None
    assert t.poll(0, 0, 5.0) is None
