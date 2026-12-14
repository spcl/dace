# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Source-integrity regressions for TileLang raw-text rewrites: a no-op copy must not touch a preceding line, and
sequential-loop and helper spellings must leave string literals alone while real code still lowers."""

import copy
import tokenize
import types

import dace
from dace import subsets
from dace.codegen.python.dialects.tilelang import TileLang, TileLangEmitter
from dace.codegen.python.dialects.triton import Triton
from dace.codegen.python.emit import generate
from dace.codegen.python.kernel import FLOAT_CONSTANT, HELPER_CALL, TileStatement, code_only_sub
from dace.codegen.python.prepare import prepare


def self_copy_sdfg(sentinel: bool) -> dace.SDFG:
    """The no-op self-copy graph, optionally ordered after a literal tasklet."""
    sdfg = dace.SDFG("self_copy_sentinel" if sentinel else "self_copy_plain")
    sdfg.add_array("a", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("out", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("k", dict(i="0:8"), schedule=dace.ScheduleType.GPU_Device)
    first, second = state.add_access("a"), state.add_access("a")
    tasklet = state.add_tasklet("twice", {"x"}, {"o"}, "o = 2 * x")
    state.add_memlet_path(state.add_read("a"), entry, first, memlet=dace.Memlet("a[i]"))
    if sentinel:
        marker = state.add_tasklet("sentinel", {}, {}, "'a = a'")
        state.add_edge(entry, None, marker, None, dace.Memlet())
        state.add_edge(marker, None, second, None, dace.Memlet())
    state.add_edge(first, None, second, None, dace.Memlet("a[i]"))
    state.add_edge(second, None, tasklet, "x", dace.Memlet("a[i]"))
    state.add_memlet_path(tasklet, exit_, state.add_write("out"), src_conn="o", memlet=dace.Memlet("out[i]"))
    return sdfg


def register_roundtrip_sdfg() -> dace.SDFG:
    """Global to register, whole-register, and register to global copies in one GPU map."""
    sdfg = dace.SDFG("register_roundtrip")
    for name in ("x", "out"):
        sdfg.add_array(name, [16], dace.float64, storage=dace.StorageType.GPU_Global)
    for name in ("src", "dst"):
        sdfg.add_transient(name, [4], dace.float64, storage=dace.StorageType.Register)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("blocks", {"i": "0:16:4"}, schedule=dace.ScheduleType.GPU_Device)
    src, dst = state.add_access("src"), state.add_access("dst")
    state.add_memlet_path(state.add_read("x"), entry, src, memlet=dace.Memlet("x[i:i+4]", other_subset="0:4"))
    state.add_edge(src, None, dst, None, dace.Memlet("src[0:4]", other_subset="0:4"))
    state.add_memlet_path(dst, exit_, state.add_write("out"), memlet=dace.Memlet("out[i:i+4]", other_subset="0:4"))
    return sdfg


def loop_grid_literals_sdfg() -> dace.SDFG:
    """A sequential loop and symbolic grid whose tasklet mixes a literal with helper arithmetic."""
    sdfg = dace.SDFG("loop_grid_literals")
    sdfg.add_symbol("N", dace.int64)
    for name in ("x", "out"):
        sdfg.add_array(name, ["N", 8], dace.int64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    outer, outer_exit = state.add_map("outer", {"i": "0:N:4"}, schedule=dace.ScheduleType.GPU_Device)
    inner, inner_exit = state.add_map("inner", {"j": "0:8"}, schedule=dace.ScheduleType.Sequential)
    tasklet = state.add_tasklet(
        "integer_ceiling",
        {"value"},
        {"result"},
        "'''literal in range(9) and int_ceil(9, 2)'''\nresult = int_ceil(value, 2)",
    )
    state.add_memlet_path(state.add_read("x"), outer, inner, tasklet, dst_conn="value", memlet=dace.Memlet("x[i, j]"))
    state.add_memlet_path(
        tasklet, inner_exit, outer_exit, state.add_write("out"), src_conn="result", memlet=dace.Memlet("out[i, j]")
    )
    return sdfg


def executable_ceil_sdfg() -> dace.SDFG:
    """A constant-grid kernel whose body still calls the integer ceiling helper."""
    sdfg = dace.SDFG("executable_ceil")
    for name in ("a", "out"):
        sdfg.add_array(name, [8], dace.int64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("k", dict(i="0:8"), schedule=dace.ScheduleType.GPU_Device)
    tasklet = state.add_tasklet("halve_up", {"x"}, {"o"}, "o = int_ceil(x, 2)")
    state.add_memlet_path(state.add_read("a"), entry, tasklet, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(tasklet, exit_, state.add_write("out"), src_conn="o", memlet=dace.Memlet("out[i]"))
    return sdfg


def render_tilelang(sdfg: dace.SDFG) -> str:
    """The prepared host module of ``sdfg`` with the TileLang dialect selected."""
    sdfg.validate()
    prepared = copy.deepcopy(sdfg)
    prepare(prepared)
    prepared.validate()
    with dace.config.set_temporary("compiler", "python", "tile_dialect", value="tilelang"):
        return generate(prepared)


def test_noop_self_copy_keeps_preceding_literal() -> None:
    """The ordered no-op copy emits nothing and leaves the sentinel byte-for-byte."""
    source = render_tilelang(self_copy_sdfg(sentinel=True))
    assert '        """a = a"""\n' in source
    assert "T.copy(a, a)" not in source
    assert "out[i * 1] = 2 * a[i * 1]" in source


def test_whole_register_copy_emits_single_copy() -> None:
    """The register to register move becomes exactly one copy call."""
    source = render_tilelang(register_roundtrip_sdfg())
    assert source.count("T.copy(src, dst)") == 1
    assert source.count("T.copy(") == 1


def test_global_register_sequences_move_element_by_element() -> None:
    """The global and register moves keep their exact per-element statements in order."""
    source = render_tilelang(register_roundtrip_sdfg())
    loads = [
        "src_e0 = x[(i) * 1]",
        "src_e1 = x[((i + 1)) * 1]",
        "src_e2 = x[((i + 2)) * 1]",
        "src_e3 = x[((i + 3)) * 1]",
    ]
    stores = [
        "out[(i) * 1] = dst_e0",
        "out[((i + 1)) * 1] = dst_e1",
        "out[((i + 2)) * 1] = dst_e2",
        "out[((i + 3)) * 1] = dst_e3",
    ]
    for line in [*loads, *stores, "T.copy(src, dst)"]:
        assert line in source
    positions = [source.index(line) for line in loads]
    assert positions == sorted(positions)
    assert max(positions) < source.index("T.copy(src, dst)")
    assert source.index("T.copy(src, dst)") < min(source.index(line) for line in stores)


def test_sequential_loop_grid_and_literal() -> None:
    """Real loop, grid, and helper calls lower while the string literal stays intact."""
    source = render_tilelang(loop_grid_literals_sdfg())
    assert "for j in T.serial(0, 8):" in source
    assert "T.Kernel(T.ceildiv(N, 4)" in source
    assert "T.ceildiv(x[i * 8 + j * 1], 2)" in source
    assert '"""literal in range(9) and int_ceil(9, 2)"""' in source
    assert "in T.serial(9)" not in source
    assert "T.ceildiv(9, 2)" not in source


def test_direct_line_boundaries_keep_strings_and_comments() -> None:
    """At the emitter boundary strings and comments survive while executable calls lower."""
    sdfg = dace.SDFG("line_boundaries")
    emitter = TileLangEmitter(sdfg, TileLang())
    for sample in [
        "for j in range(0, 8):",
        "'literal in range(9) and int_ceil(9, 2)'",
        "# comment in range(10) and int_ceil(10, 2)",
        "value = int_ceil(n, 2)",
    ]:
        emitter.line(sample)
    assert emitter.lines == [
        "for j in T.serial(0, 8):",
        "'literal in range(9) and int_ceil(9, 2)'",
        "# comment in range(10) and int_ceil(10, 2)",
        "value = T.ceildiv(n, 2)",
    ]


def test_executable_non_grid_ceil_still_lowes() -> None:
    """Narrowing the define conversion to the grid leaves body helper lowering intact."""
    source = render_tilelang(executable_ceil_sdfg())
    assert "T.Kernel(T.ceildiv(8, 1)" in source
    assert "out[i * 1] = T.ceildiv(a[i * 1], 2)" in source


def test_tstring_literal_payload_survives_helper_rewrite() -> None:
    """A t-string literal naming a helper stays byte-identical while plain code still lowers."""
    helper = lambda m: f"DICT[{m[1]}]("
    literal = 'y = t"a int_floor(x) b"\n'
    assert code_only_sub(HELPER_CALL, helper, literal) == literal
    control = 'y = f"a int_floor(x) b"\n'
    assert code_only_sub(HELPER_CALL, helper, control) == control
    assert code_only_sub(HELPER_CALL, helper, "z = int_floor(x)\n") == "z = DICT[int_floor](x)\n"


def test_tstring_literal_payload_survives_float_rewrite() -> None:
    """A t-string literal naming inf/nan stays byte-identical while plain code still lowers."""
    float_repl = lambda m: f'float("{m[1]}")'
    for literal in ['y = t"a inf b"\n', 'y = t"a nan b"\n']:
        assert code_only_sub(FLOAT_CONSTANT, float_repl, literal) == literal
    for control in ['y = f"a inf b"\n', 'y = f"a nan b"\n']:
        assert code_only_sub(FLOAT_CONSTANT, float_repl, control) == control
    assert code_only_sub(FLOAT_CONSTANT, float_repl, "z = inf + nan\n") == 'z = float("inf") + float("nan")\n'


def test_tstring_expression_hole_and_plain_code_still_rewrite() -> None:
    """Expression holes and plain code still lower while comments stay byte-identical."""
    helper = lambda m: f"DICT[{m[1]}]("
    float_repl = lambda m: f'float("{m[1]}")'
    if hasattr(tokenize, "TSTRING_MIDDLE"):
        assert code_only_sub(HELPER_CALL, helper, 'y = t"a {int_floor(x)} b"\n') == (
            'y = t"a {DICT[int_floor](x)} b"\n'
        )
        assert code_only_sub(HELPER_CALL, helper, 'y = f"a {int_floor(x)} b"\n') == (
            'y = f"a {DICT[int_floor](x)} b"\n'
        )
    else:
        assert code_only_sub(HELPER_CALL, helper, 'y = t"a {int_floor(x)} b"\n') == ('y = t"a {int_floor(x)} b"\n')
    assert code_only_sub(HELPER_CALL, helper, "z = int_floor(x)\n") == "z = DICT[int_floor](x)\n"
    assert code_only_sub(FLOAT_CONSTANT, float_repl, "z = inf + nan\n") == 'z = float("inf") + float("nan")\n'
    comment = "z = 1  # int_floor(x) inf\n"
    assert code_only_sub(HELPER_CALL, helper, comment) == comment
    assert code_only_sub(FLOAT_CONSTANT, float_repl, comment) == comment


def test_single_lane_width1_offsets_emit_single_lane() -> None:
    """Single-dim width-1 windows address one lane term on Triton and TileLang."""
    sdfg = dace.SDFG("single_lane_width1")
    sdfg.add_array("G", (64,), dace.float64)
    subset = subsets.Range.from_string("0:64")

    class FakeNode:
        widths = [1]

    for dialect, expected in [(Triton(), "0 + tl.arange(0, 1)"), (TileLang(), "0 + lane0")]:
        fake = types.SimpleNamespace(sdfg=sdfg, node=FakeNode(), dialect=dialect, lanes=lambda: [1])
        element = TileStatement.offsets(fake, "G", subset)
        assert element.indices == [expected]
        assert element.tile is True


if __name__ == "__main__":
    test_noop_self_copy_keeps_preceding_literal()
    test_whole_register_copy_emits_single_copy()
    test_global_register_sequences_move_element_by_element()
    test_sequential_loop_grid_and_literal()
    test_direct_line_boundaries_keep_strings_and_comments()
    test_executable_non_grid_ceil_still_lowes()
    test_tstring_literal_payload_survives_helper_rewrite()
    test_tstring_literal_payload_survives_float_rewrite()
    test_tstring_expression_hole_and_plain_code_still_rewrite()
    test_single_lane_width1_offsets_emit_single_lane()
