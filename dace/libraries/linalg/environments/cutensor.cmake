# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# cuTENSOR by its real file, so the program's RPATH names the directory that holds libcutensor.so.2. Debian's
# libcutensor2 keeps that library off the loader path (/usr/lib/<arch>/libcutensor/<cuda>/) and puts only the
# link-time symlink libcutensor.so on it: a plain -lcutensor links, then the program fails to load.
find_library(DACE_CUTENSOR_LIBRARY cutensor REQUIRED)
get_filename_component(DACE_CUTENSOR_LIBRARY "${DACE_CUTENSOR_LIBRARY}" REALPATH)
