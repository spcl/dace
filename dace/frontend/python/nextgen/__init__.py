# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Next-generation Python frontend, which lowers preprocessed ``@dace.program`` ASTs to verified schedule trees. See
:mod:`dace.frontend.python.nextgen.pipeline` for the stages.
"""

import ast
import copy
import dataclasses
from typing import Any
from collections.abc import Iterable, Sequence

from dace import data
from dace.cli.progress import OptionalProgressBar
from dace.config import Config
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.frontend.python import astutils, preprocessing
from dace.frontend.python.cached_program import is_python_number
from dace.frontend.python.common import SDFGClosure, interpreter_callable
from dace.frontend.python.nextgen.canonical.passes import default_passes
from dace.frontend.python.nextgen.common import (
    CanonicalViolationError,
    FrontendError,
    RuntimeSizeError,
    TreeVerificationError,
    UnsupportedFeatureError,
)
from dace.frontend.python.nextgen.lowering.emitter import TreeEmitter
from dace.frontend.python.nextgen.lowering.mechanisms.allocations import insert_allocations
from dace.frontend.python.nextgen.lowering.mechanisms.dead_temporaries import drop_unread_symbolic_temporaries
from dace.frontend.python.nextgen.lowering.mechanisms.iteration_symbols import unify_iteration_symbols
from dace.frontend.python.nextgen.lowering.mechanisms.kept_arrays import allocate_kept_arrays, connect_kept_arrays
from dace.frontend.python.nextgen.lowering.mechanisms.needless_checks import remove_needless_checks
from dace.frontend.python.nextgen.lowering.mechanisms.reachable_arrays import (
    connect_accessed_arrays,
    connect_reachable_arrays,
)
from dace.frontend.python.nextgen.lowering.mechanisms.return_elision import elide_return_copies
from dace.frontend.python.nextgen.lowering.mechanisms.runtime_indices import (
    warn_about_powers,
    warn_about_runtime_indices,
)
from dace.frontend.python.nextgen.lowering.mechanisms.slice_bounds import hoist_checks
from dace.frontend.python.nextgen.lowering.mechanisms.thread_local import serialize_thread_local_scopes
from dace.frontend.python.nextgen.lowering.parallel_calls import parse_callees
from dace.frontend.python.nextgen.lowering.registry import LoweringState
from dace.frontend.python.nextgen.lowering.rules.returns import (
    add_missing_return,
    check_return_statements,
    convert_return_values,
    own_returned_arrays,
    remove_unused_results,
    warn_about_missing_results,
)
from dace.frontend.python.nextgen.pipeline import CanonicalizationPipeline, PipelineContext
from dace.frontend.python.nextgen.semantics.context import (
    ProgramContext,
    name_facts,
)
from dace.frontend.python.nextgen.semantics.liveness import LiveNames, annotate_liveness
from dace.frontend.python.nextgen.semantics.return_form import ReturnForm
from dace.frontend.python.nextgen.verify import verify_tree
from dace.frontend.python.return_hints import ReturnHint
from dace.sdfg.sdfg import NestedDict

# Registers the lowering rules
from dace.frontend.python.nextgen.lowering import rules  # noqa: F401


def build_schedule_tree(
    name: str,
    parsed_ast: preprocessing.PreprocessedAST,
    argtypes: dict[str, data.Data],
    *,
    constants: dict[str, tuple[data.Data, Any]] | None = None,
    callback_mapping: dict[str, str] | None = None,
    callbacks: dict[str, Any] | None = None,
    arg_names: Sequence[str] | None = None,
    closure_arrays: dict[str, tuple[str, data.Data, int | None]] | None = None,
    closure: SDFGClosure | None = None,
    debug: bool = False,
    symbolic_arguments: frozenset[str] = frozenset(),
    no_callbacks: bool = False,
    interpreted: dict[tuple[Any, ...], Exception] | None = None,
    return_form: ReturnForm | None = None,
    reported: set[Any] | None = None,
    return_hint: ReturnHint | None = None,
    number_lists: Iterable[str] = (),
) -> tn.ScheduleTreeRoot:
    """
    Builds a verified schedule tree from a preprocessed Python program.

    :param name: Program name.
    :param parsed_ast: Preprocessed program AST and metadata.
    :param argtypes: Mapping from argument names to data descriptors, which the tree uses without copying them.
    :param constants: Compile-time constants as (descriptor, value) tuples.
    :param callback_mapping: Mapping from callback symbol names to original function names.
    :param callbacks: The Python functions of the callbacks, with the same keys as ``callback_mapping``.
    :param arg_names: Ordered argument names.
    :param closure_arrays: External arrays that the program uses, as a mapping from the name in the preprocessed program
        to a tuple of qualified name, descriptor, and identity of the array object or None.
    :param closure: The closure of the program, for functions that it passes to library functions.
    :param debug: If True, updates the source locations of the AST after each canonicalization pass.
    :param symbolic_arguments: Names of integer arguments that become symbols instead of scalars. The caller of a program
        can only allocate a return value with the size ``n`` if ``n`` is a symbol, so the function calls itself again
        with this parameter for such programs.
    :param no_callbacks: If True, raises an exception instead of creating callbacks to the Python interpreter.
    :param interpreted: The locations of statements that must run in the interpreter, because generating code for them
        failed (see :attr:`.LoweringState.interpreted`).
    :param return_form: Which results are Python objects. The function calls itself again with this parameter if it finds
        a ``return`` statement that disagrees with a previous one.
    :param reported: Warnings that were already shown (see :meth:`.TreeEmitter.show_warnings`).
    :param return_hint: The return type hint of the program. All ``return`` statements must fit it.
    :param number_lists: The names of arguments that are Python lists, although their type is an array.
    :return: A verified :class:`ScheduleTreeRoot`.
    :raises CallbackNotAllowedError: If the program, or a function that it calls, needs a callback that is not allowed.
    """
    reported = set() if reported is None else reported
    original_ast = astutils.copy_tree(parsed_ast.preprocessed_ast)  # Canonicalization changes the program
    program = _program_node(parsed_ast)

    # Canonicalization
    pipeline_context = PipelineContext(name, parsed_ast.filename, parsed_ast.program_globals, argtypes)
    pipeline = CanonicalizationPipeline(default_passes(), debug=debug)
    program = pipeline.run(program, pipeline_context)

    known_names = annotate_liveness(program.body)

    def create_context(descriptors: dict[int, data.Data]) -> ProgramContext:
        """Creates the semantic context, with copies of the given descriptors (by ``id``) instead of themselves."""
        types = {name: descriptors.get(id(descriptor), descriptor) for name, descriptor in argtypes.items()}
        context = ProgramContext(
            name, parsed_ast.filename, types, parsed_ast.program_globals, constants or {}, symbolic_arguments
        )
        context.closure = closure or context.closure
        context.no_callbacks = name if no_callbacks else None
        context.live_names = LiveNames(known_names, context.revision)
        numbers = {name: is_python_number(descriptor) for name, descriptor in types.items()}
        context.name_facts = name_facts(program.body, numbers)
        context.number_lists |= {context.argument_containers.get(each, each) for each in number_lists}
        context.callback_callables.update(
            {name: interpreter_callable(function) for name, function in (callbacks or {}).items()}
        )
        for reference_name, (qualified_name, descriptor, identity) in (closure_arrays or {}).items():
            descriptor = descriptors.get(id(descriptor), descriptor)
            container = context.register_closure_array(reference_name, qualified_name, descriptor, identity)
            context.bind(reference_name, container)
        context.analyze_sequences(program.body)
        return context

    def create_state(context: ProgramContext) -> LoweringState:
        """Creates an empty tree, which shares its containers with the context."""
        root = tn.ScheduleTreeRoot(
            name=name,
            children=[],
            containers=context.containers,
            symbols=context.symbols,
            constants=context.constants,
            folded_constants=context.folded_constants,
            callback_mapping=dict(callback_mapping or {}),
            arg_names=[context.argument_containers.get(each, each) for each in arg_names or argtypes],
            resolve_write_conflicts=True,
        )
        return LoweringState(context, TreeEmitter(root, context.revision, context.aliases))

    def create_separate_state() -> LoweringState:
        used = [*argtypes.values(), *(descriptor for _, descriptor, _ in (closure_arrays or {}).values())]
        return create_state(create_context({id(descriptor): copy.deepcopy(descriptor) for descriptor in used}))

    context = create_context({})

    context.return_hint = return_hint
    context.return_form = (return_form or ReturnForm()).restarted(context.revision)

    def restart(symbols: frozenset[str]) -> tn.ScheduleTreeRoot:
        """Converts the program again, after finding out more about its results."""
        return build_schedule_tree(
            name,
            dataclasses.replace(parsed_ast, preprocessed_ast=original_ast),
            argtypes,
            constants=constants,
            callback_mapping=callback_mapping,
            callbacks=callbacks,
            arg_names=arg_names,
            closure_arrays=closure_arrays,
            closure=closure,
            debug=debug,
            symbolic_arguments=symbols,
            no_callbacks=no_callbacks,
            interpreted=interpreted,
            return_form=context.return_form,
            reported=reported,
            return_hint=return_hint,
            number_lists=number_lists,
        )

    # Lowering finds the results in the session of the outermost program
    parse_callees(program.body, context, create_separate_state)

    # Lowering. The number of statements is a lower bound, as inlined functions also advance the progress bar.
    state = create_state(context)
    warn_about_missing_results(program, state, is_hinted=return_hint is not None)
    check_return_statements(program.body, state)
    add_missing_return(program, context.return_form, return_hint)
    state.interpreted = interpreted or {}
    root = state.emitter.root
    total_statements = sum(1 for node in ast.walk(program) if isinstance(node, ast.stmt))
    state.progress = OptionalProgressBar(n=total_statements, title=f"Parsing {name}")
    try:
        state.lower_body(program.body)
    except RuntimeSizeError as error:
        return restart(error.symbolic_arguments)
    except Exception:
        warn_about_powers(state)
        state.emitter.show_warnings(reported)  # They can explain the error
        state.emitter.raise_rejected_callbacks()  # The error can be a result of the callback
        raise
    finally:
        state.progress.done()
    if context.return_form.changed:
        return restart(symbolic_arguments)
    state.emitter.raise_rejected_callbacks()

    remove_needless_checks(root, context.callback_callables)
    hoist_checks(state)
    convert_return_values(root, context.untyped_returns)
    remove_unused_results(root)
    own_returned_arrays(root, state)

    # The following passes need the complete tree, in which all uses of a container are visible
    elide_return_copies(root)

    drop_unread_symbolic_temporaries(root, context.symbolic_scalar_values)

    allocate_kept_arrays(root, state)
    connect_kept_arrays(root, state)
    state.emitter.show_warnings(reported)

    serialize_thread_local_scopes(root)

    unify_iteration_symbols(root)

    connect_accessed_arrays(root, context.callback_accesses, context.closure, context.closure_identities)
    if Config.get_bool("frontend", "conservative_callbacks"):
        connect_reachable_arrays(root)

    for name in context.aliases.reversed:  # No node uses these views
        del context.containers[name]
    insert_allocations(root, state.emitter.created_in)

    # The tree does not need to record changes anymore
    root.containers, root.symbols, root.constants, root.callback_mapping, root.folded_constants = (
        NestedDict(root.containers),
        dict(root.symbols),
        dict(root.constants),
        dict(root.callback_mapping),
        set(root.folded_constants),
    )

    # Verification
    verify_tree(root, context.tasklet_names)

    warn_about_runtime_indices(root, parsed_ast.filename, state.emitter)
    warn_about_powers(state)
    state.emitter.show_warnings(reported)

    # Creates functions from the source code of callbacks, so that the tree and its SDFG can be called directly
    root.materialize_callbacks()
    return root


def parse_program(program, *args, debug: bool = False, **kwargs) -> tn.ScheduleTreeRoot:
    """
    Preprocesses a :class:`DaceProgram` and builds a verified schedule tree from it.

    :param program: The ``@dace.program`` to lower.
    :param args: Examples of positional arguments, which define the types of parameters without type hints.
    :param debug: See :func:`build_schedule_tree`.
    :param kwargs: Examples of keyword arguments.
    :return: A verified :class:`ScheduleTreeRoot`.
    """
    return program.to_schedule_tree(*args, debug=debug, **kwargs)


def _program_node(parsed_ast: preprocessing.PreprocessedAST) -> ast.FunctionDef:
    program_ast = parsed_ast.preprocessed_ast
    node = program_ast.body[0] if isinstance(program_ast, ast.Module) else program_ast
    if not isinstance(node, ast.FunctionDef):
        raise FrontendError("Expected a preprocessed FunctionDef as frontend input", parsed_ast.filename)
    return node


__all__ = [
    "build_schedule_tree",
    "parse_program",
    "FrontendError",
    "UnsupportedFeatureError",
    "CanonicalViolationError",
    "TreeVerificationError",
]
