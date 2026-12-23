# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The run-time check of a fact about a container: one parallel pass that counts where the fact fails."""

from dace import SDFG, dtypes
from dace.memlet import Memlet
from dace.sdfg.state import ControlFlowBlock
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import with_wcr


def count_violations(
    sdfg: SDFG,
    host: ControlFlowBlock,
    count: str,
    table: str,
    ranges: dict[str, str],
    elements: tuple[str, str],
    violated: str,
    meaning: str,
    expected: str = "",
) -> str:
    """Count, right before ``host``, the points of ``ranges`` where ``violated`` holds, and return ``count``.

    :param count: The new symbol that receives the count.
    :param elements: The subsets of ``table`` that ``violated`` reads as ``__lo`` and ``__hi``. The names keep clear of
                     the program's containers.
    :param meaning: What a counted point is and what the count decides, for the hint of the check's map.
    :param expected: A number of violations that is no failure, subtracted from the count.
    """
    if count not in sdfg.symbols:
        sdfg.add_symbol(count, dtypes.int64)
    total = sdfg.add_array(f"{count}_total", [1], dtypes.int64, transient=True, find_new_name=True)[0]
    region = host.parent_graph
    value = f"{total}[0] - ({expected})" if expected else f"{total}[0]"
    scan = region.add_state_before(
        host, f"{count}_check", is_start_block=region.start_block is host, assignments={count: value}
    )
    zero = region.add_state_before(scan, f"{count}_zero", is_start_block=region.start_block is scan)
    init = zero.add_tasklet(f"{count}_zero", {}, {"__out": None}, "__out = 0")
    zero.add_edge(init, "__out", zero.add_write(total), None, Memlet(f"{total}[0]"))
    entry, exit_ = scan.add_map(f"{count}_scan", ranges)
    entry.specialization_hint = f"runtime check: one pass over {table} counts {meaning}"
    step = scan.add_tasklet(
        f"{count}_step", {"__lo": None, "__hi": None}, {"__out": None}, f"__out = 1 if {violated} else 0"
    )
    source = scan.add_read(table)
    for conn, element in zip(("__lo", "__hi"), elements):
        scan.add_memlet_path(source, entry, step, dst_conn=conn, memlet=Memlet(f"{table}[{element}]"))
    scan.add_memlet_path(
        step, exit_, scan.add_write(total), src_conn="__out", memlet=with_wcr(Memlet(f"{total}[0]"), "+")
    )
    return count
