# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

import ast
import copy
from collections.abc import Callable
from typing import Any

from dace.frontend.python.schedule_tree.static_evaluation import UNRESOLVED, try_resolve_static_value

from dace import data
from dace.data.pydata import PythonDict, merge_python_dict_component_descriptors

DescriptorInference = Callable[[ast.AST], data.Data | None]
ScalarDescriptorInference = Callable[[ast.AST, data.Data | None], data.Data | None]
EvaluationContextFactory = Callable[[], dict[str, Any]]


def infer_dict_literal_descriptor(
    node: ast.Dict, infer_descriptor: DescriptorInference, infer_scalar_descriptor: ScalarDescriptorInference
) -> PythonDict:
    key_descriptors = []
    value_descriptors = []
    for key, value in zip(node.keys, node.values):
        if key is None:
            return PythonDict(transient=True)
        key_descriptors.append(infer_descriptor(key) or infer_scalar_descriptor(key, None))
        value_descriptors.append(infer_descriptor(value) or infer_scalar_descriptor(value, None))
    return PythonDict(
        merge_python_dict_component_descriptors(key_descriptors, transient=True),
        merge_python_dict_component_descriptors(value_descriptors, transient=True),
        transient=True,
    )


def infer_dict_subscript_descriptor(
    descriptor: data.Data, slice_node: ast.AST, evaluation_context: EvaluationContextFactory
) -> data.Data | None:
    if not isinstance(descriptor, PythonDict):
        return None
    key_value = try_resolve_static_value(slice_node, evaluation_context())
    if key_value is UNRESOLVED:
        return None
    result = copy.deepcopy(descriptor.value_type)
    result.transient = True
    return result
