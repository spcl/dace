<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# 20: one SymPy printer family

## Goal

Every SymPy expression reaches code text through ONE printer class family: a base with the rules all targets share,
and one small subclass per target. No printed text is parsed again to repair it.

## Today: five routes

| Route | Where | Problem |
|---|---|---|
| `DaceSympyPrinter` behind `symstr` / `sym2cpp` | `dace/symbolic.py:4475` (~570 lines), `dace/codegen/common.py:69` | one class prints C++ AND Python: 41 `if self.cpp_mode` branches; C++ dialects (`cpf_lowering.Dialect`: RUNTIME, standalone C) are a second axis |
| `SDFGPythonPrinter` | `dace/frontend/python/astutils.py:252` | a second Python printer (SymPy `PythonCodePrinter`, `Mod` as `PyMod`) used by `astutils.unparse` |
| bare `sympy.pycode` | `transformation/interstate/branch_elimination.py:1121`, `sdfg/tasklet_utils.py:416,422`, `sdfg/type_inference.py:142,150`, `canonicalize/idiom_recognition/mask_guarded_accumulation.py:313,323` | SymPy's own spelling: `Mod` is floored, no DaCe functions (`int_floor`), so the result depends on the call site |
| Python backend repairs | `codegen/python/emit.py` `expr()`: `symstr(cpp_mode=False)` then `reciprocals`, `binary_extrema`, `c_modulo`, and `integer_code` for bounds | prints, parses, rewrites, unparses up to four times per expression |
| CUDA Tile C++ | `codegen/python/dialects/cuda_tile_cpp.py` `cpp()`, `CppKernelEmitter.expression` | Python text, then `cppunparse.pyexpr2cpp`, then regexes for templates and namespaces |

## Design

```
DacePrinter(sympy.printing.str.StrPrinter)          shared rules
 |-- CppPrinter          dialect: RUNTIME | STANDALONE_C (cpf_lowering.Dialect)
 |    `-- TileCppPrinter     ct:: names, dace_tile:: helpers (CUDA Tile C++)
 `-- PythonPrinter       final Python: c_mod for %, two-operand Min/Max, 1.0 / x, shifts for 2**e
      `-- TilePrinter         names from Dialect.functions / Dialect[name] (Triton, cuTile, TileLang)
```

**Shared rules in `DacePrinter`** (every `_print_*` that today branches on `cpp_mode` only to pick a spelling):
typed symbols and `TypedConstant`, `Integer`, `Float` (shortest round-trip), `Rational` (with `fp_ctype`), `Min`/`Max`,
`floor`/`ceiling`, `Mod`/`CMod`/`int_floor`/`int_ceil`/`py_mod`, `Pow`/`ipow`/`reciprocal`, comparisons,
`Not`, booleans, `inf`/`nan`, array subscripts (`arrays`).

**Per-target table** (class attributes, not branches):

| Entry | C++ | Python | Example |
|---|---|---|---|
| `operators` | `/` truncates, `%` truncates | `//` floors, `%` floors | integer division and modulo |
| `helpers` | `py_floor`, `int_ceil`, `py_mod`, `c_mod` (runtime) | `int_floor`, `int_ceil`, `py_mod`, `c_mod` (prelude) | names of the integer helpers |
| `literals` | `true`, `false`, `nullptr`, `INFINITY`, `NAN` | `True`, `False`, `None`, `inf`, `nan` | |
| `calls` | `dace::math::...`, `cpf_lowering.RUNTIME_QUALIFIED_MATH` | `np.` / `math.` | math functions |
| `max_arity` | 2 (`max(a, b)`) | 2 for tile DSLs, any for host Python | `Max(a, b, c)` |

The integer helpers already go through one table for the Python tile DSLs (`Dialect.integer_ops`, commit
8fe99a5296); `TilePrinter` reads `Dialect[name]` for every helper.

**Memoization**: `symstr` is cached on its arguments (see its docstring on resolving the dialect before the cache).
Keep that: the cache key becomes `(expression, printer class, dialect, fp_ctype, arrays)`. Printer instances hold no
per-expression state.

## Steps

1. **Byte-identical C++ first.** Build a corpus of printed expressions: run `canonicalize` + C++ codegen over the CPF
   test programs (`tests/codegen/cpf`) and the corpus, and record every `symstr(..., cpp_mode=True)` input and output
   (patch `symstr` in a recording run). Same for `cpp_mode=False`.
2. Split `DaceSympyPrinter` into `DacePrinter` + `CppPrinter` + `PythonPrinter` with the same outputs; `symstr`
   picks the class from `cpp_mode` (keep the signature: main-owned callers pass `cpp_mode`). Check: both recorded
   corpora reprint identically. Only then delete the `cpp_mode` branches.
3. `PythonPrinter` absorbs the emit.py repairs (print `c_mod`, two-operand extrema, `1.0 / x`, shifts directly).
   Check: the Python backend tests (`tests/codegen/python_backend/`) generate the same module text as before for
   every test; delete `reciprocals`, `binary_extrema`, `c_modulo` (for SymPy text; tasklet CODE still needs the AST
   rewrite since tasklets are not SymPy), `integer_code`.
4. Replace `SDFGPythonPrinter` and the `sympy.pycode` call sites with `PythonPrinter`. For each call site write down
   whether it wants SDFG text (C-truncating `%`, then `PyMod`) or plain Python; `astutils.unparse` wants SDFG text.
5. `TilePrinter` and `TileCppPrinter`; delete `cpp()`'s expression regexes (keep the template-bracket mapping for
   type names if still needed).

## Risks

- `symbolic.py` is a core file shared with main: keep `symstr`, `sym2cpp` and `DaceSympyPrinter` (as an alias of the
  dispatching function or class) so main-owned code and downstream repos keep working.
- `fp_ctype` changes `Rational` printing; the recorded corpus must include fp32 kernels.
- Integer semantics: a wrong `%` or `//` spelling is a silent miscompile. The corpus diff in step 2 is the gate.

## Done when

One printer family, `cpp_mode` branches gone, no SymPy text re-parsed in the Python backend, the five routes reduced to
`symstr` with a target, recorded corpora byte-identical for C++.
