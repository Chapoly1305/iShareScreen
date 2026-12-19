"""AVC RTP loss waits briefly for NACK repair without reordering frames."""
from __future__ import annotations

import threading
import time
import types

from isharescreen.proxy.media.quality_gate import FrameQualityGate
from isharescreen.proxy.session import Session


def _group_session() -> Session:
    session = Session.__new__(Session)
    session._video_codec = "avc"
    session._reset_group_state()
    session._ssrc_to_tile = {}
    session._decoder = None
    return session


def test_sequence_sort_handles_65535_to_zero_wrap():
    packets = [
        (0, False, b"zero"),
        (1, True, b"one"),
        (65534, False, b"penultimate"),
        (65535, False, b"last"),
    ]

    ordered = Session._sorted_group_packets(packets)

    assert [p[0] for p in ordered] == [65534, 65535, 0, 1]


def test_missing_first_packet_of_next_group_waits_for_repair():
    session = _group_session()
    session._last_group_marker_seq[0x1000] = 10
    key = (0x1000, 200)

    session._queue_video_group_packet(*key, 12, True, b"end")

    assert key in session._group_repair_deadline
    assert key in session._pending_groups


def test_incomplete_marker_waits_and_late_packet_unblocks_in_order():
    session = _group_session()
    flushed: list[tuple[int, int]] = []

    def flush(key):
        flushed.append(key)
        grp = session._pending_groups[key]
        markers = [seq for seq, marker, _payload in grp if marker]
        if markers:
            session._last_group_marker_seq[key[0]] = markers[-1]
        session._pending_groups.pop(key, None)
        session._group_arrival.pop(key, None)
        session._group_repair_deadline.pop(key, None)
        session._recently_flushed[key] = time.monotonic()

    session._flush_group = flush
    first = (0x1000, 100)
    later = (0x1000, 200)

    session._queue_video_group_packet(*first, 10, False, b"a")
    session._queue_video_group_packet(*first, 12, True, b"c")
    session._queue_video_group_packet(*later, 13, True, b"next")

    assert first in session._group_repair_deadline
    assert flushed == []

    # Retransmitted seq=11 completes the blocked AU. It must flush before the
    # already-complete later timestamp.
    session._queue_video_group_packet(*first, 11, False, b"b")

    assert flushed == [first, later]


def test_missing_marker_blocks_later_group_until_timeout():
    session = _group_session()
    session._last_group_marker_seq[0x1000] = 9
    session._decoder = types.SimpleNamespace(
        _gate=FrameQualityGate(1),
        mark_reference_chain_broken=lambda _trigger: None,
    )
    session._ssrc_to_tile = {0x1000: 0}
    session._tx_wakeup = threading.Event()
    flushed: list[tuple[int, int]] = []

    def flush(key):
        flushed.append(key)
        grp = session._pending_groups.pop(key)
        session._group_arrival.pop(key, None)
        session._group_repair_deadline.pop(key, None)
        markers = [seq for seq, marker, _payload in grp if marker]
        if markers:
            session._last_group_marker_seq[key[0]] = markers[-1]

    session._flush_group = flush
    missing_marker = (0x1000, 100)
    later = (0x1000, 200)
    session._queue_video_group_packet(*missing_marker, 10, False, b"tail")
    session._queue_video_group_packet(*later, 12, True, b"next")

    assert missing_marker in session._group_repair_deadline
    assert flushed == []

    session._group_repair_deadline[missing_marker] = time.monotonic() - 0.001
    session._evict_stale_groups()

    assert flushed == [later]


def test_wholly_missing_au_retransmission_restores_decode_order():
    session = _group_session()
    session._last_group_marker_seq[0x1000] = 9
    flushed: list[tuple[int, int]] = []

    def flush(key):
        flushed.append(key)
        grp = session._pending_groups.pop(key)
        session._group_arrival.pop(key, None)
        session._group_repair_deadline.pop(key, None)
        markers = [seq for seq, marker, _payload in grp if marker]
        if markers:
            session._last_group_marker_seq[key[0]] = markers[-1]

    session._flush_group = flush
    later = (0x1000, 200)
    retransmitted = (0x1000, 100)

    # AU 100 (seq 10-12) was wholly absent, so AU 200 exposes the gap first.
    session._queue_video_group_packet(*later, 13, True, b"later")
    assert later in session._group_repair_deadline

    # Its NACK retransmission arrives later in wall-clock time but must decode
    # first based on sequence distance from the last consumed marker.
    session._queue_video_group_packet(*retransmitted, 10, False, b"a")
    session._queue_video_group_packet(*retransmitted, 11, False, b"b")
    session._queue_video_group_packet(*retransmitted, 12, True, b"c")

    assert flushed == [retransmitted, later]


def test_expired_repair_drops_frame_and_arms_reference_recovery():
    session = _group_session()
    gate = FrameQualityGate(1)
    broken: list[str] = []
    session._decoder = types.SimpleNamespace(
        _gate=gate,
        mark_reference_chain_broken=broken.append,
    )
    session._ssrc_to_tile = {0x1000: 0}
    session._tx_wakeup = threading.Event()
    session._flush_ready_groups = lambda _ssrc: None
    key = (0x1000, 100)

    session._queue_video_group_packet(*key, 10, False, b"a")
    session._queue_video_group_packet(*key, 12, True, b"c")
    session._group_repair_deadline[key] = time.monotonic() - 0.001

    session._evict_stale_groups()

    assert key not in session._pending_groups
    assert gate._keyframe_required == {0}
    assert len(broken) == 1
    assert "NACK/reorder timeout" in broken[0]
    assert session._tx_wakeup.is_set()


def test_sequence_gap_wakes_nack_without_immediate_decoder_failure():
    session = Session.__new__(Session)
    gate = FrameQualityGate(1)
    session._decoder = types.SimpleNamespace(_gate=gate)
    session._ssrc_to_tile = {0x1000: 0}
    session._max_seq = {0x1000: 10}
    session._roc = {0x1000: 0}
    session._nack_pending = __import__("collections").defaultdict(set)
    session._seq_gaps = __import__("collections").defaultdict(dict)
    session._received_pkts = 0
    session._lost_pkts = 0
    session._lost_pkts_per_tile = [0]
    session._last_video_pkt_t = 0.0
    session._tx_wakeup = threading.Event()

    session._track_seq(0x1000, 12)

    assert session._nack_pending[0x1000] == {11}
    assert gate._keyframe_required == set()
    assert session._tx_wakeup.is_set()


def _nack_session() -> Session:
    session = Session.__new__(Session)
    session._ssrc_to_tile = {0x1000: 0}
    session._max_seq = {0x1000: 10}
    session._roc = {0x1000: 0}
    session._nack_pending = __import__("collections").defaultdict(set)
    session._seq_gaps = __import__("collections").defaultdict(dict)
    session._received_pkts = 0
    session._lost_pkts = 0
    session._lost_pkts_per_tile = [0]
    session._last_video_pkt_t = 0.0
    session._tx_wakeup = threading.Event()
    return session


def test_long_burst_gap_nacks_every_missing_packet():
    session = _nack_session()

    session._track_seq(0x1000, 10 + 60)

    assert session._nack_pending[0x1000] == set(range(11, 70))


def test_discontinuity_is_not_nacked():
    session = _nack_session()

    session._track_seq(0x1000, 10 + 5000)

    assert not session._nack_pending[0x1000]


def _hevc_tile_session() -> Session:
    session = Session.__new__(Session)
    session._video_codec = "hevc"
    session._reset_group_state()
    session._ssrc_to_tile = {0x1000: 0}
    session._decoder = types.SimpleNamespace(
        _gate=FrameQualityGate(1),
        mark_reference_chain_broken=lambda _trigger: None,
    )
    session._tx_wakeup = threading.Event()
    session._last_group_marker_seq[0x1000] = 9
    return session


def test_lost_tail_on_silent_tile_is_dropped_without_waiting_for_the_ttl():
    # The frame's last packet (the marker) is lost and the tile then sends
    # nothing more. Tiles share one decode order, so holding this AU for the
    # full TTL would freeze every tile.
    from isharescreen.proxy import session as session_mod
    session = _hevc_tile_session()
    key = (0x1000, 100)
    session._queue_video_group_packet(*key, 10, False, b"a")
    session._queue_video_group_packet(*key, 11, False, b"b")

    session._evict_stale_groups()
    assert key in session._pending_groups          # may still be arriving

    session._pending_groups[key].last_rx -= session_mod._HEVC_TAIL_QUIET_S + 0.001
    session._evict_stale_groups()

    assert key not in session._pending_groups
    assert 0 in session._decoder._gate.bad_tiles



def test_late_tail_of_dropped_au_is_logged_once_plus_marker(caplog):
    from isharescreen.proxy import session as session_mod
    session = _hevc_tile_session()
    key = (0x1000, 100)
    session._queue_video_group_packet(*key, 10, False, b"a")
    session._pending_groups[key].last_rx -= session_mod._HEVC_TAIL_QUIET_S + 0.001
    session._evict_stale_groups()
    assert key not in session._pending_groups

    with caplog.at_level("INFO", logger="isharescreen.proxy.session"):
        session._queue_video_group_packet(*key, 11, False, b"b")
        session._queue_video_group_packet(*key, 12, False, b"c")
        session._queue_video_group_packet(*key, 13, True, b"d")
    late = [r.getMessage() for r in caplog.records
            if "late packet for dropped AU" in r.getMessage()]
    assert len(late) == 2
    assert "seq=11 marker=False" in late[0]
    assert "seq=13 marker=True" in late[1] and "late packets so far 3" in late[1]
    assert key not in session._pending_groups     # still discarded


def test_reordered_packet_is_taken_back_out_of_loss_counters():
    session = _nack_session()
    session._track_seq(0x1000, 13)              # 11 and 12 skipped
    assert session._lost_pkts == 2 and session._lost_pkts_per_tile == [2]
    session._track_seq(0x1000, 11)              # late, not lost
    assert session._lost_pkts == 1 and session._lost_pkts_per_tile == [1]
    assert 11 not in session._nack_pending[0x1000]
    session._track_seq(0x1000, 11)              # duplicate late copy
    assert session._lost_pkts == 1


def test_au_still_arriving_after_ttl_is_not_dropped():
    from isharescreen.proxy import session as session_mod
    session = _hevc_tile_session()
    key = (0x1000, 100)
    session._queue_video_group_packet(*key, 10, False, b"a")
    # The first packet is older than the TTL, but packets are still flowing.
    session._group_arrival[key] -= session_mod._PENDING_GROUP_TTL_S + 0.01
    session._queue_video_group_packet(*key, 11, False, b"b")
    session._evict_stale_groups()
    assert key in session._pending_groups


def test_au_older_than_max_age_is_dropped_even_if_active():
    from isharescreen.proxy import session as session_mod
    session = _hevc_tile_session()
    key = (0x1000, 100)
    session._queue_video_group_packet(*key, 10, False, b"a")
    session._group_arrival[key] -= session_mod._PENDING_GROUP_MAX_AGE_S + 0.01
    session._evict_stale_groups()
    assert key not in session._pending_groups


def test_idle_avc_group_is_dropped_after_ttl():
    from isharescreen.proxy import session as session_mod
    session = _group_session()
    key = (0x2000, 100)
    session._queue_video_group_packet(*key, 10, False, b"a")
    session._evict_stale_groups()
    assert key in session._pending_groups
    session._pending_groups[key].last_rx -= session_mod._PENDING_GROUP_TTL_S + 0.01
    session._evict_stale_groups()
    assert key not in session._pending_groups



def test_stale_gap_from_previous_wrap_does_not_cancel_real_loss():
    session = _nack_session()
    session._max_seq = {0x1000: 4}
    session._track_seq(0x1000, 6)               # 5 skipped and counted lost
    assert session._lost_pkts == 1
    for step in range(1, 0x10000 + 5):          # once around: 5 arrives in order
        session._track_seq(0x1000, (6 + step) & 0xFFFF)
    session._track_seq(0x1000, 5)               # late duplicate of the in-order 5
    assert session._lost_pkts == 1
