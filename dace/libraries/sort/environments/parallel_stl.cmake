# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# libstdc++ runs the parallel algorithms on TBB exactly when <tbb/tbb.h> is visible, and only then the program must
# link TBB. A runtime-only install (libtbb.so.2 without headers or libtbb.so) takes the serial backend and links nothing.
include(CheckIncludeFileCXX)
# Compile only: the header alone references TBB symbols, so a linked probe would fail exactly where TBB exists
set(DACE_PARALLEL_STL_TRY_TYPE ${CMAKE_TRY_COMPILE_TARGET_TYPE})
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
check_include_file_cxx(tbb/tbb.h DACE_PARALLEL_STL_TBB)
set(CMAKE_TRY_COMPILE_TARGET_TYPE ${DACE_PARALLEL_STL_TRY_TYPE})
if(DACE_PARALLEL_STL_TBB)
  list(APPEND DACE_LIBS tbb)
endif()
