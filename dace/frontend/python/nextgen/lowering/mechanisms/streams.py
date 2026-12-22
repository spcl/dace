# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Lowering of stream accesses.

``stream.push(value)`` normally uses the replacement registry, whose replacements can create states and thus cannot run
in maps. There, the push of a single element becomes a tasklet with a dynamic memlet to the stream.
"""

import ast

from dace import data, dtypes, subsets
from dace.frontend.python.nextgen.lowering.access import resolve_access
from dace.frontend.python.nextgen.lowering.registry import LoweringState
from dace.frontend.python.nextgen.semantics.values import symbolic_ast
from dace.memlet import Memlet


def access_statement(statement: ast.Expr, state: LoweringState) -> ast.stmt | None:
    """
    Converts ``stream << value`` and ``stream >> array`` to calls of ``push`` and ``pop``.

    :return: The statement, or None if the operands are not a stream and a value or array.
    """
    stream, other = statement.value.left, statement.value.right
    receiver = resolve_access(stream, state) if isinstance(stream, (ast.Name, ast.Attribute)) else None
    if receiver is None or not isinstance(receiver.descriptor, data.Stream):
        return None
    if isinstance(statement.value.op, ast.LShift):
        result = ast.Expr(ast.Call(ast.Attribute(stream, "push", ast.Load()), [other], []))
    else:
        destination = resolve_access(other, state) if isinstance(other, ast.Name) else None
        if destination is None or not isinstance(destination.descriptor, data.Array):
            return None
        size = symbolic_ast(destination.descriptor.total_size)
        pop = ast.Call(ast.Attribute(stream, "pop", ast.Load()), [size], [])
        result = ast.Assign(targets=[ast.Subscript(other, ast.Slice(), ast.Store())], value=pop)
    return ast.fix_missing_locations(ast.copy_location(result, statement))


def lower_stream_push(call: ast.Call, statement: ast.stmt, state: LoweringState) -> bool:
    """
    Emits a tasklet that pushes a single element to a stream, in a map or consume scope.

    :return: False if the call is not a push of one element, or not in a dataflow scope.
    """
    if not state.emitter.in_dataflow_scope:
        return False
    if not isinstance(call.func, ast.Attribute) or call.func.attr != "push":
        return False
    if not isinstance(call.func.value, (ast.Name, ast.Attribute)):
        return False
    if len(call.args) != 1 or call.keywords:
        # A push with a number of elements cannot become a tasklet
        return False

    receiver = resolve_access(call.func.value, state)
    if receiver is None or not isinstance(receiver.descriptor, data.Stream):
        return False
    if isinstance(receiver.descriptor.dtype, dtypes.pyobject):
        return False

    value = resolve_access(call.args[0], state)
    if value is None or value.indirect or value.subset.num_elements() != 1:
        return False

    line = getattr(statement, "lineno", 0)
    in_memlet = Memlet(data=value.container, subset=value.subset)
    out_memlet = Memlet(data=receiver.container, subset=subsets.Range.from_array(receiver.descriptor), dynamic=True)
    state.emitter.emit_tasklet(f"push_{line}", "__out = __inp", {"__inp": in_memlet}, {"__out": out_memlet})
    return True
