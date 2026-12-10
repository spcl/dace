Copyright 2026 ETH Zurich and the DaCe authors. SPDX-License-Identifier: BSD-3-Clause

# Review: MPI nodes and token-based ordering across main and extended

Status: review + design, 10 December 2026. No code change yet. Scope:
`dace/libraries/comm/nodes/` and the `main` ↔ `extended` difference.

## 1. What the nodes do today

- `CommNode.side_effects` gates whether transformations may remove or reorder a node.
  On `main` it is `False` for every communication; on `extended` it is `True`, with the
  comment that every communication is visible to the other ranks in issue order and
  only communicator queries are pure.
- A nonblocking collective (`NonblockingCommNode`) writes an opaque `MPI_Request` to
  its `_request` scalar output; `Wait` takes a pointer to that scalar and calls
  `MPI_Wait`. The packed-buffer passes (`pack_noncontiguous_buffers`) insert copies
  for non-contiguous operands, and the nonblocking validation requires the buffers to
  be contiguous until the wait.
- NCCL has no request: a connected `_request` is set to an integer token (zero) by
  `nccl_request`, and `Wait` launches the NCCL group. The token is documented as
  "orders the operation before its Wait without MPI".
- `operand_subsets = "squeeze"` makes the expansion read a slice in place; a View is
  not inserted in front of the buffer.

The order of two communication nodes that touch **disjoint** buffers is not represented
by an SDFG edge. Codegen emits a topological order, which may be the graph's insertion
order, but no transformation is obliged to keep it. `side_effects` prevents deletion
and most reordering on `extended`; on `main`, with `side_effects = False`, a dead-code
or move transformation may legally drop or reorder a communication whose request is
not consumed.

## 2. The defect in one sentence

The SDFG records *what* a communication reads and writes, not *when* it must be
issued relative to another communication; the current answer (`side_effects`) is a
branch-dependent blanket flag, not an ordering relation.

Consequences:

1. On `main`, two sends with disjoint buffers and unused requests can be removed.
2. On `extended`, they cannot be removed, but their relative order is still not a
   dependency; a scheduler that reorders independent nodes can reorder them.
3. A nonblocking operation's `_request` is a host pointer. Reading it after GPU work
   makes the host wait for the stream, so the request cannot also serve as a portable
   ordering token.
4. `MPI_Request` is an opaque type; the SDFG is not portable between an MPI and a
   non-MPI build when the request scalar is part of the graph.

## 3. Token designs

### A. Control-token edges (portable, pass-only)

Add to every communication node and to `Wait` two integer connectors,
`_token_in` and `_token_out` (int32), and **one scalar transient per link**
(`__dace_comm_token_<i>`). A pass `TokenizeCommOrder` walks each state in program order
and, for each consecutive pair, inserts `token_i` with
`token_out(previous) -> token_i -> token_in(next)` (and the same for a wait). One shared
scalar would make every interior node both read and write the same node, a two-cycle;
one transient per link keeps the state a DAG. Codegen assigns no data meaning to the
token: the edges force the topological order and keep the nodes live.

- Works on `main` and `extended`: connectors are added per node instance
  (`LibraryNode.add_in_connector`), a stable API on both branches; no class attribute
  changes and no codegen change beyond an ignored scalar.
- Removes the need for `side_effects = True` as the only protection: a tokenized node
  has a reader, so DCE cannot remove it. `side_effects` stays as a safeguard.
- Does not replace the request: `Wait` still completes the `MPI_Request`; the token
  only fixes issue order. That is the correct separation — "order" and "completion"
  are different relations.
- Limitation: a token edge is a total order per state, which may serialize
  independent operations. The pass can chain only operations whose buffers overlap or
  that target the same peer/communicator; the conservative default is all of them.

### B. Request-table tokens (portable, codegen change)

Replace the opaque `_request` with an int32 id into a runtime table
`MPI_Request __dace_requests[N]` (allocated per program). `Isend` writes its id,
`Wait(id)` calls `MPI_Wait(&table[id], ...)`. The id is also the ordering token, so
design A's edges become the same mechanism.

- Portable: no opaque pointer in the SDFG; the graph serializes the same on main and
  extended.
- Portable and branch-neutral: no opaque pointer in the SDFG, so the graph serializes
  the same on main and extended. An int32 request is still a host output of device
  work, so this does **not** by itself remove the host wait; ordering through buffer/GPU
  connectors (as the NCCL expansion does) is what avoids that.
- Cost: every expansion that writes or reads `_request` changes; needs a branch guard
  or a shared helper. NCCL already uses a token, so the two backends converge.

### Recommendation

Implement **A** first: it is a pass and two connectors, testable on both branches, and
it fixes the removal/reorder defect without touching codegen. Plan **B** as the
follow-up that unifies MPI requests with NCCL tokens; it needs the expansion changes
and a runtime table but is the long-term portable representation.

The pass is implemented as `dace/transformation/passes/tokenize_comm_order.py`; it adds the
connectors and one token transient per link, and `tests/passes/copy_lowering_plan_test.py`
checks the link count and idempotence.

## 4. Pass algorithm (A)

```text
for state in sdfg.states():
    comms = [n for n in topological_order(state) if is_communication(n)]
    add transient __dace_comm_token: int32 (once per SDFG)
    token = access_node(__dace_comm_token)
    for previous, current in pairs(comms):
        ensure previous has _token_out and current has _token_in
        state.add_edge(previous, "_token_out", token, None, empty_memlet)
        state.add_edge(token, None, current, "_token_in", empty_memlet)
```

An empty memlet on a scalar is already legal in SDFG (`Memlet()`); the edges are
control dependencies. The pass must skip a node that already has a token input, and it
must run after `pack_noncontiguous_buffers` (so the copies are inside the tokenized
region) and before codegen DCE.

## 5. Compatibility matrix

| Branch | side_effects | token A | token B |
| --- | --- | --- | --- |
| `main` | `False` for comm | pass-only, works | needs expansion change |
| `extended` | `True` for comm | pass-only, works | needs expansion change |
| NCCL | token already | A + NCCL token coexist | B unifies |

The pass uses only `SDFGState.add_edge`, `LibraryNode.add_in_connector`/
`add_out_connector`, and `Memlet()`; none of these changed between the branches.

## 6. Tests

1. **Unit:** a state with two `Isend`/`Irecv` pairs on disjoint buffers; after
   `TokenizeCommOrder`, the topological order is the insertion order and both sends
   remain after dead-code elimination (on `main`, before the pass, the second may be
   removed).
2. **MPI:** two ranks exchange two messages with tags; the token chain fixes the tag
   order and the receiver observes tag 1 before tag 2. Run under `mpiexec -n 2`.
3. **Serialization:** save and load the tokenized SDFG on both branches; the token
   scalar is an ordinary int32 array, so the graph round-trips.
4. **No-op:** a state with one communication gets no token chain (nothing to order).

## 7. Smaller observations from the review

- `side_effects = True` is correct but coarse; it should not be the only ordering
  mechanism, and `main`'s `False` is a latent correctness bug for communications
  whose requests are unused.
- `Wait` optionally returns tag/source; on NCCL it reports -1. A tokenized wait should
  keep that behavior.
- `pack_noncontiguous_buffers` inserts copies before the operation; the copies must be
  inside the token region, otherwise a reorder can move the pack after the send.
- The `_request` output of a nonblocking operation should be optional for MPI as well
  once B exists; today MPI requires it, NCCL does not.
