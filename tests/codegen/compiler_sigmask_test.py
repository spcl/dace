# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests the SIGCHLD unblocking that keeps CMake from hanging under MPI/Slurm launchers.

MPI/Slurm launchers (``srun``, ``mpirun``) start their tasks with SIGCHLD *blocked* in the
signal mask, which every child inherits; CMake/KWSys reaps the helper processes it spawns
during configure (``uname``, compiler-id / ABI test binaries) via SIGCHLD, so with SIGCHLD
blocked it spins forever in ``select()`` leaving ``<defunct>`` children -- the daint
configure hang. ``build_subprocess_sigmask`` unblocks SIGCHLD only for the duration of the
fork and restores the caller's mask afterwards.
"""

import os
import signal

import pytest

from dace.codegen.compiler import build_subprocess_sigmask

pytestmark = pytest.mark.skipif(os.name != "posix", reason="pthread_sigmask/SIGCHLD are POSIX-only")


def test_sigchld_unblocked_inside_and_restored_after():
    """Simulates a launcher: SIGCHLD blocked on entry must be deliverable inside, blocked again after."""
    original = signal.pthread_sigmask(signal.SIG_BLOCK, [])
    try:
        # Reproduce the launcher condition: SIGCHLD blocked on entry.
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGCHLD})
        assert signal.SIGCHLD in signal.pthread_sigmask(signal.SIG_BLOCK, [])

        with build_subprocess_sigmask():
            # Inside the context (i.e. across the fork) SIGCHLD must be deliverable.
            assert signal.SIGCHLD not in signal.pthread_sigmask(signal.SIG_BLOCK, [])

        # The caller's mask must be restored exactly after the context exits.
        assert signal.SIGCHLD in signal.pthread_sigmask(signal.SIG_BLOCK, [])
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, original)


def test_unblocked_mask_is_left_alone():
    original = signal.pthread_sigmask(signal.SIG_BLOCK, [])
    try:
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGCHLD})
        assert signal.SIGCHLD not in signal.pthread_sigmask(signal.SIG_BLOCK, [])

        with build_subprocess_sigmask():
            assert signal.SIGCHLD not in signal.pthread_sigmask(signal.SIG_BLOCK, [])

        # Still deliverable, and no spurious change to the rest of the mask.
        assert signal.SIGCHLD not in signal.pthread_sigmask(signal.SIG_BLOCK, [])
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, original)


if __name__ == "__main__":
    test_sigchld_unblocked_inside_and_restored_after()
    test_unblocked_mask_is_left_alone()
