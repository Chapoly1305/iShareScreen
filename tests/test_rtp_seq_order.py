"""One wrap-aware RTP ordering is shared by the burst and live paths."""
import pytest

from isharescreen.proxy.media.nalu import sort_by_rtp_seq


@pytest.mark.parametrize("seqs,expected", [
    ([0, 65535, 1, 65534], [65534, 65535, 0, 1]),
    ([0, 65535], [65535, 0]),
    ([7, 5, 6], [5, 6, 7]),
    ([40000, 39999], [39999, 40000]),
    ([], []),
])
def test_sort_by_rtp_seq(seqs, expected):
    assert [p[0] for p in sort_by_rtp_seq([(s, b"") for s in seqs])] == expected

