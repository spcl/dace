// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <omp.h>

#include <algorithm>
#include <vector>

// Weak, so a program linked against a BLAS without these OpenBLAS extensions (netlib through the distro
// alternatives) still links; their addresses are then null.
extern "C" {
int openblas_get_parallel(void);
int openblas_get_num_threads(void);
void openblas_set_num_threads(int num_threads);
}
#pragma weak openblas_get_parallel
#pragma weak openblas_get_num_threads
#pragma weak openblas_set_num_threads

namespace dace {

    namespace blas {

        // A pthreads OpenBLAS (openblas_get_parallel() == 1) runs its own thread pool beside libgomp's team, and a
        // call between two OpenMP regions competes for the cores with the team's still-spinning workers:
        // contour_integral's LU solves ran 12x slower that way than with OpenBLAS kept on one thread. DaCe
        // parallelizes through OpenMP, so such a build is kept single-threaded; an OpenMP build shares the team.
        // The count is process-wide: returns the one before (0 when unchanged) for RestoreOpenBlasThreads at exit, so
        // the host process and the children it forks later get their own count back.
        inline int DeferOpenBlasThreadsToOpenMP() {
            if (openblas_get_parallel != nullptr && openblas_get_num_threads != nullptr &&
                openblas_set_num_threads != nullptr && openblas_get_parallel() == 1) {
                int before = openblas_get_num_threads();
                openblas_set_num_threads(1);
                return before;
            }
            return 0;
        }

        // Only a count still at the pin is ours to give back: another program, or the host, that set its own count
        // since keeps it, however late this program exits.
        inline void RestoreOpenBlasThreads(int before) {
            if (before > 0 && openblas_get_num_threads() == 1) {
                openblas_set_num_threads(before);
            }
        }

    }  // namespace blas

}  // namespace dace
