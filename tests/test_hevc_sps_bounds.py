"""SPS/RPS parsing must reject absurd counts instead of looping on them."""
import pytest

from isharescreen.proxy.media import hevc_rps
from isharescreen.proxy.media.bitstream import BitReader


def test_corrupt_short_term_rps_count_raises_value_error():
    # The bit reader returns zeros past the end, so a corrupt SPS can decode
    # a huge exp-Golomb count; it must fail fast, not loop ~2**32 times.
    sps = bytes(64)  # all-zero RBSP: every ue(v) saturates at 2**32 - 1
    with pytest.raises(ValueError, match="num_short_term_ref_pic_sets"):
        hevc_rps.parse_sps(sps)


def test_corrupt_rps_picture_count_bails():
    # num_negative_pics = ue(v) of 32 zero bits → ~2**32; must return quickly.
    br = BitReader(bytes(16))
    out = hevc_rps._parse_st_ref_pic_set(br, 0, 1, [])
    assert out.deltas == []
