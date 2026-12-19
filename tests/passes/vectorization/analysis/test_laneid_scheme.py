# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Unit tests for the chunked lane-id naming helper used by vectorization."""

from dace.transformation.passes.vectorization.utils.name_schemes import LaneIdScheme


def test_make_dim_emits_canonical_chunk():
    assert LaneIdScheme.make_dim("a", 0, 3) == "a_lane0id_3"
    assert LaneIdScheme.make_dim("a", 1, 5) == "a_lane1id_5"
    assert LaneIdScheme.make_dim("foo_bar", 2, 7) == "foo_bar_lane2id_7"


def test_make_multi_chains_chunks():
    assert LaneIdScheme.make_multi("a", []) == "a"
    assert LaneIdScheme.make_multi("a", [(0, 3)]) == "a_lane0id_3"
    assert LaneIdScheme.make_multi("a", [(0, 3), (1, 5)]) == "a_lane0id_3_lane1id_5"
    assert LaneIdScheme.make_multi("a", [(0, 3), (1, 5), (2, 7)]) == "a_lane0id_3_lane1id_5_lane2id_7"


def test_parse_peels_only_the_trailing_chunk():
    assert LaneIdScheme.parse("a_lane0id_3") == ("a", 3)
    assert LaneIdScheme.parse("a_lane2id_7") == ("a", 7)
    assert LaneIdScheme.parse("a_lane0id_3_lane1id_5") == ("a_lane0id_3", 5)
    assert LaneIdScheme.parse("a_lane0id_") is None
    assert LaneIdScheme.parse("a_lane0id_x") is None
    assert LaneIdScheme.parse("idx") is None


def test_parse_chunks_decomposes_full_chain():
    assert LaneIdScheme.parse_chunks("a") is None
    assert LaneIdScheme.parse_chunks("a_lane0id_3") == ("a", ((0, 3),))
    assert LaneIdScheme.parse_chunks("a_lane0id_3_lane1id_5") == ("a", ((0, 3), (1, 5)))


def test_is_lane_fanned_matches_parse():
    cases = [
        ("idx", False),
        ("idx_lane0id_0", True),
        ("idx_lane1id_3", True),
        ("idx_lane0id_3_lane1id_5", True),
        ("foo_lane0id_x", False),
        ("foo_lane0id_", False),
    ]
    for name, expected in cases:
        assert LaneIdScheme.is_lane_fanned(name) is expected, name


def test_base_of_strips_every_chunk():
    assert LaneIdScheme.base_of("a") == "a"
    assert LaneIdScheme.base_of("a_lane0id_3") == "a"
    assert LaneIdScheme.base_of("a_lane0id_3_lane1id_5") == "a"
    assert LaneIdScheme.base_of("foo_lane0id_3_lane1id_5_lane2id_7") == "foo"


def test_peel_dim_removes_only_that_dim():
    assert LaneIdScheme.peel_dim("a", 0) is None
    assert LaneIdScheme.peel_dim("a_lane0id_3", 0) == "a"
    assert LaneIdScheme.peel_dim("a_lane0id_3", 1) is None
    assert LaneIdScheme.peel_dim("a_lane0id_3_lane1id_5", 0) == "a_lane1id_5"
    assert LaneIdScheme.peel_dim("a_lane0id_3_lane1id_5", 1) == "a_lane0id_3"


def test_varies_with_dim():
    assert LaneIdScheme.varies_with_dim("a", 0) is False
    assert LaneIdScheme.varies_with_dim("a_lane0id_3", 0) is True
    assert LaneIdScheme.varies_with_dim("a_lane0id_3", 1) is False
    assert LaneIdScheme.varies_with_dim("a_lane0id_3_lane1id_5", 0) is True
    assert LaneIdScheme.varies_with_dim("a_lane0id_3_lane1id_5", 1) is True
    assert LaneIdScheme.varies_with_dim("a_lane0id_3_lane1id_5", 2) is False


def test_round_trip_make_multi_parse_chunks():
    chunks = ((0, 3), (1, 5), (2, 7))
    name = LaneIdScheme.make_multi("foo", chunks)
    assert LaneIdScheme.parse_chunks(name) == ("foo", chunks)


if __name__ == "__main__":
    test_make_dim_emits_canonical_chunk()
    test_make_multi_chains_chunks()
    test_parse_peels_only_the_trailing_chunk()
    test_parse_chunks_decomposes_full_chain()
    test_is_lane_fanned_matches_parse()
    test_base_of_strips_every_chunk()
    test_peel_dim_removes_only_that_dim()
    test_varies_with_dim()
    test_round_trip_make_multi_parse_chunks()
