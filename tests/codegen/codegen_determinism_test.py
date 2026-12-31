# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""generate_code must emit the same source for the same SDFG, run to run.

Six independently-named struct dtypes with no dependency on each other expose the bug: framecode's
custom-type emission iterated a plain ``set()`` of typeclasses, and ``typeclass.__hash__`` folds in
``hash(self.type)`` -- for a struct that is ``hash(ctypes.Structure)``, the default id()-based object
hash. ``id()`` of a module-level singleton class moves with ASLR from one process to the next, so the
struct definitions came out in a different order across runs even with PYTHONHASHSEED pinned
(PYTHONHASHSEED only seeds str/bytes hashing, not the default object hash). Two structs already flip
order some of the time; six make a same-order coincidence between independent processes vanishingly
unlikely, so the test is not a coin flip.
"""

import os
import subprocess
import sys
import textwrap

import pytest

import dace
from dace.codegen import codegen

_STRUCT_NAMES = ["S_ALPHA", "S_BRAVO", "S_CHARLIE", "S_DELTA", "S_ECHO", "S_FOXTROT"]


def _build_sdfg() -> dace.SDFG:
    structs = [dace.struct(name, x=dace.float64, y=dace.int32) for name in _STRUCT_NAMES]

    sdfg = dace.SDFG("codegen_determinism_repro")
    state = sdfg.add_state()
    for i, s in enumerate(structs):
        sdfg.add_array(f"in_{i}", [2], dtype=s)
        sdfg.add_array(f"out_{i}", [2], dtype=s)
        t = state.add_tasklet(
            f"copy_{i}", {"ia"}, {"oa": dace.pointer(s)}, "oa->x = ia.x; oa->y = ia.y;", language=dace.Language.CPP
        )
        r = state.add_read(f"in_{i}")
        w = state.add_write(f"out_{i}")
        state.add_edge(r, None, t, "ia", dace.Memlet.simple(f"in_{i}", "0"))
        state.add_edge(t, "oa", w, None, dace.Memlet.simple(f"out_{i}", "0"))

    sdfg.validate()
    return sdfg


def _generate_source(sdfg: dace.SDFG) -> str:
    code_objects = codegen.generate_code(sdfg)
    return "\n".join(co.clean_code for co in code_objects)


# Self-contained: run in a fresh interpreter via `-c`, so it does not depend on this test module
# being importable under whatever sys.path pytest collected it with.
_SUBPROCESS_SCRIPT = textwrap.dedent("""
    import dace
    from dace.codegen import codegen

    names = ['S_ALPHA', 'S_BRAVO', 'S_CHARLIE', 'S_DELTA', 'S_ECHO', 'S_FOXTROT']
    structs = [dace.struct(name, x=dace.float64, y=dace.int32) for name in names]

    sdfg = dace.SDFG('codegen_determinism_repro')
    state = sdfg.add_state()
    for i, s in enumerate(structs):
        sdfg.add_array(f'in_{i}', [2], dtype=s)
        sdfg.add_array(f'out_{i}', [2], dtype=s)
        t = state.add_tasklet(f'copy_{i}', {'ia'}, {'oa': dace.pointer(s)}, 'oa->x = ia.x; oa->y = ia.y;',
                               language=dace.Language.CPP)
        r = state.add_read(f'in_{i}')
        w = state.add_write(f'out_{i}')
        state.add_edge(r, None, t, 'ia', dace.Memlet.simple(f'in_{i}', '0'))
        state.add_edge(t, 'oa', w, None, dace.Memlet.simple(f'out_{i}', '0'))

    sdfg.validate()
    code_objects = codegen.generate_code(sdfg)
    import sys
    sys.stdout.write('\\n'.join(co.clean_code for co in code_objects))
    """)

_SUBPROCESS_SAMPLES = 5


def _generate_in_subprocess(hashseed, script=_SUBPROCESS_SCRIPT) -> str:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    if hashseed is None:
        env.pop("PYTHONHASHSEED", None)
    else:
        env["PYTHONHASHSEED"] = hashseed
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return result.stdout


def _assert_stable_across_processes(hashseed):
    samples = [_generate_in_subprocess(hashseed) for _ in range(_SUBPROCESS_SAMPLES)]
    first = samples[0]
    for i, sample in enumerate(samples[1:], start=1):
        assert sample == first, (
            f"generate_code produced different source in fresh-process sample {i} than sample 0 "
            f"for the same SDFG (PYTHONHASHSEED={hashseed!r})"
        )


def test_generate_code_same_process_is_deterministic():
    sdfg = _build_sdfg()
    first = _generate_source(sdfg)
    second = _generate_source(sdfg)
    assert first == second


def test_generate_code_deterministic_across_processes_pythonhashseed_0():
    _assert_stable_across_processes("0")


def test_generate_code_deterministic_across_processes_pythonhashseed_unset():
    _assert_stable_across_processes(None)


#: Two nested SDFGs that assign the same symbols: inlining the second one renames all of them.
INLINED_ASSIGNMENTS = textwrap.dedent("""
    import sys
    import dace

    names = ['a_block', 'b_block', 'c_block', 'd_block', 'e_block', 'f_block']
    sdfg = dace.SDFG('inlined_assignments')
    sdfg.add_array('index', [len(names)], dace.int64)
    sdfg.add_array('out', [2], dace.int64)
    before = None
    for position in range(2):
        inner = dace.SDFG(f'reader_{position}')
        inner.add_array('index', [len(names)], dace.int64)
        inner.add_array('out', [2], dace.int64)
        for name in names:
            inner.add_symbol(name, dace.int64)
        first, second = inner.add_state('first', is_start_block=True), inner.add_state('second')
        values = {name: f'index[{number}]' for number, name in enumerate(names)}
        inner.add_edge(first, second, dace.InterstateEdge(assignments=values))
        tasklet = second.add_tasklet('total', {}, {'o'}, 'o = ' + ' + '.join(names))
        second.add_edge(tasklet, 'o', second.add_write('out'), None, dace.Memlet(f'out[{position}]'))
        state = sdfg.add_state(f'outer_{position}', is_start_block=before is None)
        node = state.add_nested_sdfg(inner, {'index'}, {'out'})
        state.add_edge(state.add_read('index'), None, node, 'index', dace.Memlet(f'index[0:{len(names)}]'))
        state.add_edge(node, 'out', state.add_write('out'), None, dace.Memlet('out[0:2]'))
        if before is not None:
            sdfg.add_edge(before, state, dace.InterstateEdge())
        before = state
    sys.stdout.write(sdfg.generate_code()[0].clean_code)
    """)


# Reproducer: dbcsr read its block indices in another order from run to run
def test_inlined_assignments_keep_their_order_under_every_hash_seed() -> None:
    first, second = (_generate_in_subprocess(seed, INLINED_ASSIGNMENTS) for seed in ("0", "1"))
    assert first.count("= index[") == 12, "both nested SDFGs are inlined"
    assert first == second


#: A state that assigns six symbols on the edge to a state that adds them up.
ASSIGNMENTS = """
import sys
import dace

names = ['a_block', 'b_block', 'c_block', 'd_block', 'e_block', 'f_block']
sdfg = dace.SDFG('assignments')
sdfg.add_array('index', [len(names)], dace.int64)
sdfg.add_array('out', [1], dace.int64)
for name in names:
    sdfg.add_symbol(name, dace.int64)
first, second = sdfg.add_state('first', is_start_block=True), sdfg.add_state('second')
values = {name: f'index[{number}]' for number, name in enumerate(names)}
sdfg.add_edge(first, second, dace.InterstateEdge(assignments=values))
tasklet = second.add_tasklet('total', {}, {'o'}, 'o = ' + ' + '.join(names))
second.add_edge(tasklet, 'o', second.add_write('out'), None, dace.Memlet('out[0]'))
"""

RENAMED_ALIASES = f"""{ASSIGNMENTS}
from dace.sdfg.dealias import remove_symbol_aliases

sys.stdout.write(str(remove_symbol_aliases(sdfg, {{'N': ' + '.join(names)}})))
sys.stdout.write(sdfg.generate_code()[0].clean_code)
"""

NESTED_SUBGRAPH = f"""{ASSIGNMENTS}
from dace.sdfg.graph import SubgraphView
from dace.transformation.helpers import nest_sdfg_subgraph

state = nest_sdfg_subgraph(sdfg, SubgraphView(sdfg, [first, second]), start=first)
(nested,) = [node.sdfg for node in state.nodes() if isinstance(node, dace.nodes.NestedSDFG)]
sys.stdout.write(str(list(nested.symbols)))
sys.stdout.write(sdfg.generate_code()[0].clean_code)
"""


#: The symbols a C++ tasklet reads become declarations in front of its code when their nested SDFG is inlined.
CPP_TASKLET = """
import sys
import dace

names = ['a_block', 'b_block', 'c_block', 'd_block', 'e_block', 'f_block']
inner = dace.SDFG('inner')
inner.add_array('out', [1], dace.int64)
for name in names:
    inner.add_symbol(name, dace.int64)
state = inner.add_state()
tasklet = state.add_tasklet('total', {}, {'o'}, 'o = ' + ' + '.join(names) + ';', language=dace.Language.CPP)
state.add_edge(tasklet, 'o', state.add_write('out'), None, dace.Memlet('out[0]'))
sdfg = dace.SDFG('cpp_tasklet')
sdfg.add_symbol('N', dace.int64)
sdfg.add_array('out', [1], dace.int64)
state = sdfg.add_state()
mapping = {name: f'N + {number}' for number, name in enumerate(names, 1)}
node = state.add_nested_sdfg(inner, {}, {'out'}, mapping)
state.add_edge(node, 'out', state.add_write('out'), None, dace.Memlet('out[0]'))
sys.stdout.write(sdfg.generate_code()[0].clean_code)
"""


# Reproducer: qe_cegterg declared the sizes of its matrix products in another order from run to run (cpp_tasklet)
@pytest.mark.parametrize(
    "script",
    [RENAMED_ALIASES, NESTED_SUBGRAPH, CPP_TASKLET],
    ids=["renamed_aliases", "nested_subgraph", "cpp_tasklet"],
)
def test_symbols_keep_their_order_under_every_hash_seed(script: str) -> None:
    first, second = (_generate_in_subprocess(seed, script) for seed in ("0", "1"))
    assert "f_block" in first
    assert first == second


if __name__ == "__main__":
    test_generate_code_same_process_is_deterministic()
    test_generate_code_deterministic_across_processes_pythonhashseed_0()
    test_generate_code_deterministic_across_processes_pythonhashseed_unset()
