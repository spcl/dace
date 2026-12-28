"""Time bound on parsing nested loops (lowering-mechanisms F10: the cost is exponential in the depth of the nest)."""
import os
import sys

import dace
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loop_depth_parse_time import parse_time  # noqa: E402


@pytest.mark.xfail(strict=True, raises=AssertionError, reason='owner: WP3 (mechanisms/loop_carried.py:53-72)')
def test_loop_depth_parse_time(tmp_path):
    with dace.config.set_temporary('frontend', 'use_nextgen', value=True):
        parse_time(2, str(tmp_path))  # imports and caches
        assert parse_time(10, str(tmp_path)) < 5.0


if __name__ == '__main__':
    pytest.main([__file__])
