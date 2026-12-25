# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Canonicalization pipeline of the next-generation Python frontend, which has the following stages:

1. **Canonicalization** reduces the preprocessed AST to the Canonical Python AST (CPA). Statements that cannot be
   reduced become ``OpaqueStmt`` with their inputs and outputs.
2. **Semantic binding** determines the containers, symbols and types that names refer to, when lowering needs them.
3. **Lowering** applies one rule to each statement, which emits schedule tree nodes.
4. **Verification** checks the resulting tree.

The canonical form is verified once, after all canonicalization passes.
"""

import ast
from typing import Protocol, runtime_checkable

from dace.frontend.python.nextgen.canonical.cpa import ExplicitConsume, verify_canonical


@runtime_checkable
class CanonicalPass(Protocol):
    """A transformation of the AST."""

    #: Name of the pass, for diagnostics.
    name: str

    def apply(self, tree: ast.FunctionDef, context: "PipelineContext") -> ast.FunctionDef:
        """Transform the AST in place or return a replacement tree."""
        ...


class PipelineContext:
    """Information that all canonicalization passes share."""

    def __init__(self, name: str, filename: str, global_vars: dict, argtypes: dict):
        self.name = name
        self.filename = filename
        self.global_vars = global_vars
        self.argtypes = argtypes
        #: Number of generated names, which makes names unique across passes
        self._name_counter = 0

    def fresh_name(self, prefix: str = "__tmp") -> str:
        """Creates a name that is unique in the program."""
        result = f"{prefix}{self._name_counter}"
        self._name_counter += 1
        return result


class CanonicalizationPipeline:
    """Runs canonicalization passes in order, and checks that the result is canonical."""

    def __init__(self, passes: list[CanonicalPass], debug: bool = False):
        """
        :param passes: The passes in order.
        :param debug: If True, updates the source locations of the AST after each pass.
        """
        self.passes = passes
        self.debug = debug

    def run(self, tree: ast.FunctionDef, context: PipelineContext) -> ast.FunctionDef:
        # The progress bar only appears for long programs
        from dace.cli.progress import optional_progressbar

        for pass_object in optional_progressbar(
            self.passes, title=f"Canonicalizing {context.name}", n=len(self.passes)
        ):
            result = pass_object.apply(tree, context)
            tree = result if result is not None else tree
            if self.debug:
                ast.fix_missing_locations(tree)
        ast.fix_missing_locations(tree)
        for node in ast.walk(tree):
            # The passes do not transform the contents of explicit scopes
            if isinstance(node, ExplicitConsume) and node.scope_body:
                body = ast.copy_location(ast.parse(f"def {node.label}(): pass").body[0], node)
                body.body = node.statements
                node.statements = self.run(body, context).body
        verify_canonical(tree, filename=context.filename, global_vars=context.global_vars)
        return tree
