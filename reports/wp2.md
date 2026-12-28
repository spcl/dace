# WP2: Lists and tuples with Python value semantics

Started from `16242854f` (`fix/base` after WP0).

## What was implemented

| Rule | State | How |
| --- | --- | --- |
| 1. Snapshot at creation | done | `static_values.with_current_values`: elements that can be rebound while the sequence is in use are copied (numbers) or get a second name (arrays, objects). `RebindingAnalysis` decides which ones, so `(i, j)` in a loop stays symbolic |
| 2. Pre-analysis | done | `semantics/list_ownership.py` (new), computed lazily by `ProgramContext.analyze_sequences` for the program and for each inlined function |
| 3. Interpreter-owned lists are `pyobject` containers | done | `rules/assign.py:_create_list`. `len` of an object is a typed `int64` result |
| 4. Everything else stays static | done | |
| 5. The callback rule never raises for sequences | done | The failure is deleted. `rules/callbacks.py:_create_modified_lists` creates the list in the interpreter if the analysis missed it |
| 6. List arguments | done | `DaceProgram._modified_lists`: a list argument that the program may modify is a `pyobject` argument. Others still become arrays |

The analysis is flow-insensitive. Each name has two properties (identity of the object, identity of its elements), which
assignments, displays, loops and calls connect. Calls of Python functions use the effect of the function, from its source
code. Calls of unknown functions modify all their arguments.

Defects that the plan does not mention and that the change made visible or that have the same cause:

- `row = t[0]` copied the array instead of referring to it, so that `row[0] = 1` was lost (`selected_element`).
- `for v in [x, y]:` was unrolled in preprocessing before its elements were evaluated, so that a body that assigns `y`
  changed the items. Such loops are now unrolled by the new frontend (`preprocessing.py:_changes_items`).
- `joins.py` stored a sequence with run-time elements after the branches, although its elements may only exist in a branch.
  It is now stored in the branch (`TreeEmitter.continued_scope`).
- Comparisons of sequences (`7 in (1, 7)`, `xs == [1, n]`) became symbolic expressions and failed in SymPy
  (`InferenceService._compare_sequences`).
- A slice of an opaque Python object was inferred as an array of objects, in which a list cannot be stored.
- `A[f()] += 1` called `f` twice (canonicalization, owned by WP8). Without a fix, `augassign_side_effect_index` would have
  changed from `rejected` to `wrong`.

## Decisions

- A list that is only returned or aliased, but never modified, stays static. The plan lists both as reasons for
  ownership, but the result is the same and there are no additional callbacks.
- `index` and `count` do not make a list interpreter-owned. `copy` only concerns the elements.
- A tuple that contains an interpreter-owned list stays static: its elements refer to the same objects. A list that
  contains one becomes a Python object.
- Functions that are not decorated but have source code are analyzed instead of treated as modifying.
- `xs += [1]` only requires a Python list if another name refers to the list.
- `Binding.version` was neither used nor deleted: `constant_integer_arguments` compares whole `Binding` objects and thereby
  reads it, and WP1 and WP7 change the class.
- `d = t[0]` still copies the array if `t` is the result of a call that becomes one node with several outputs (nested SDFGs
  and library calls such as `np.split`). With an alias, `test_representation_of_calls[False-True]` lost a write:
  `InlineSDFG` drops the order of a write to one output that only follows from another output of the node. This is a defect
  in `dace/transformation/interstate/sdfg_nesting.py`, which WP1 (rule 3) can also run into.
