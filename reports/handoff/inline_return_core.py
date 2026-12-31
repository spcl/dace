"""Known defect in shared code, found while fixing the second remaining item (not fixed; also on ``main``).

An SDFG that is built with the API, without a frontend: ``for i in range(3): if A[0] > 3: return; A[0] += 1`` is a nested
SDFG in a "middle" SDFG that has a return itself, which is a nested SDFG of the program. After simplification, the loop
runs to its end. ``InlineMultistateSDFG`` lowers the returns of the middle SDFG with
``inline_control_flow_regions(lower_returns=True)``, which also replaces the loop of the innermost SDFG by states, and
``ControlFlowRaising`` raises loops before returns. The frontend avoids it by marking such calls ``no_inline``.

Run with PYTHONPATH=<repo>. The exit status is 1 while the defect exists."""

import sys
import warnings

import numpy as np

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, ReturnBlock

warnings.simplefilter("ignore")


def loop_with_return(name: str) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_symbol("i", dace.int64)
    loop = LoopRegion("loop", "i < 3", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    first = loop.add_state("first", is_start_block=True)
    branch = ConditionalBlock("branch")
    loop.add_node(branch)
    loop.add_edge(first, branch, dace.InterstateEdge())
    body = ControlFlowRegion("then", sdfg=sdfg)
    body.add_node(ReturnBlock("return"), is_start_block=True)
    branch.add_branch(CodeBlock("A[0] > 3"), body)
    increment = loop.add_state("increment")
    loop.add_edge(branch, increment, dace.InterstateEdge())
    tasklet = increment.add_tasklet("add", {"a"}, {"b"}, "b = a + 1")
    increment.add_edge(increment.add_read("A"), None, tasklet, "a", dace.Memlet("A[0]"))
    increment.add_edge(tasklet, "b", increment.add_write("A"), None, dace.Memlet("A[0]"))
    return sdfg


def calling(inner: dace.SDFG, name: str, no_inline: bool) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [1], dace.float64)
    state = sdfg.add_state()
    call = state.add_nested_sdfg(inner, {"A"}, {"A"})
    call.no_inline = no_inline
    state.add_edge(state.add_read("A"), None, call, "A", dace.Memlet("A[0]"))
    state.add_edge(call, "A", state.add_write("A"), None, dace.Memlet("A[0]"))
    return sdfg


def middle_with_return(inner: dace.SDFG, name: str) -> dace.SDFG:
    sdfg = calling(inner, name, no_inline=True)
    first = sdfg.start_block
    early = ConditionalBlock("early")
    sdfg.add_node(early, is_start_block=True)
    sdfg.add_edge(early, first, dace.InterstateEdge())
    body = ControlFlowRegion("then", sdfg=sdfg)
    body.add_node(ReturnBlock("return"), is_start_block=True)
    early.add_branch(CodeBlock("A[0] > 100"), body)
    return sdfg


failed = False
for simplify in (False, True):
    program = calling(middle_with_return(loop_with_return("inner"), "middle"), f"program_{simplify}", no_inline=False)
    if simplify:
        program.simplify()
    results = []
    for start in (5.0, 2.0, 0.0):
        A = np.full(1, start)
        program(A=A)
        results.append(float(A[0]))
    failed |= results != [5.0, 4.0, 3.0]
    print(
        f"simplify={simplify!s:5}", results, "SAME" if results == [5.0, 4.0, 3.0] else "DIFFERENT from [5.0, 4.0, 3.0]"
    )
sys.exit(failed)
