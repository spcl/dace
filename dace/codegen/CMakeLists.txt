# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
cmake_minimum_required(VERSION 3.18)
project(dace_program)

# Every target here ends up in a dlopen'ed shared library, so PIC is not optional. Global rather
# than a configurable compiler argument, which could drop it, and CMake spells it per compiler
# (-fPIC for the host, -Xcompiler=-fPIC for nvcc).
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# General options
set(DACE_PROGRAM_NAME "dace_program" CACHE STRING "Name of DaCe program")
set(DACE_SRC_DIR "" CACHE STRING "Root directory of generated code files")
set(DACE_FILES "" CACHE STRING "List of host code files relative to the root of the source directory")
set(DACE_LIBS "" CACHE STRING "Extra libraries")
set(DACE_CPP_STANDARD "20" CACHE STRING "C++ standard to use for compilation (e.g., 14, 17, 20, 23, 26)")
set(DACE_CMAKE_FILES "" CACHE STRING "List of additional CMake files to include")
set(DACE_PCH_DIR "" CACHE STRING "Directory holding a precompiled <dace/dace.h>")

# CUDA
set(DACE_CUDA_ARCHITECTURES_DEFAULT "" CACHE STRING "Default CUDA architectures in case native not found")

# Target detection
set(DACE_ENABLE_MPI OFF)
set(DACE_ENABLE_CUDA OFF)
set(DACE_ENABLE_HIP OFF)

# Split list by target
foreach(DACE_FILE ${DACE_FILES})
  # Extract the target from the folder name
  get_filename_component(DACE_FILE_NAME "${DACE_FILE}" NAME_WE)
  get_filename_component(DACE_FILE_EXT "${DACE_FILE}" EXT)
  get_filename_component(DACE_FILE_SUBDIR "${DACE_FILE}" DIRECTORY)
  get_filename_component(DACE_FILE_DIR "${DACE_FILE_SUBDIR}" DIRECTORY)
  get_filename_component(DACE_FILE_TARGET "${DACE_FILE_DIR}" NAME)
  get_filename_component(DACE_FILE_TARGET_TYPE "${DACE_FILE_SUBDIR}" NAME)
  if(DACE_FILE_TARGET STREQUAL "")
    # If there is no subtype, the directory of the file is the target directly
    set(DACE_FILE_TARGET ${DACE_FILE_TARGET_TYPE})
    set(DACE_FILE_TARGET_TYPE "")
  endif()
  # Make the path absolute
  set(DACE_FILE ${DACE_SRC_DIR}/${DACE_FILE})
  # Now treat the file according to the deduced target
  if(${DACE_FILE_TARGET} STREQUAL "experimental_cuda" OR ${DACE_FILE_TARGET} STREQUAL "cuda")
    if(${DACE_FILE_TARGET_TYPE} MATCHES "hip")
      set(DACE_ENABLE_HIP ON)
      set(DACE_HIP_FILES ${DACE_HIP_FILES} ${DACE_FILE})
    else()
      set(DACE_ENABLE_CUDA ON)
      set(DACE_CPP_FILES ${DACE_CPP_FILES} ${DACE_FILE})
    endif()
  elseif(${DACE_FILE_TARGET} STREQUAL "mpi")
    set(DACE_ENABLE_MPI ON)
    set(DACE_CPP_FILES ${DACE_CPP_FILES} ${DACE_FILE})
  else()
    set(DACE_CPP_FILES ${DACE_CPP_FILES} ${DACE_FILE})
  endif()
  if(NOT DACE_FILE_EXT STREQUAL ".cu")
    list(APPEND DACE_GENERATED_HOST_FILES ${DACE_FILE})
  endif()
endforeach()

# Reuse the precompiled DaCe runtime header. Generated host sources only: force-including it into an
# environment's aux .cpp or a .cu can break a file that never asked for it. Mismatched flags are
# ignored by the compiler. -iquote is searched before every -I, so the cached .gch shadows the runtime's
# dace/dace.h, which still serves the build should the cache entry be evicted.
if(DACE_PCH_DIR AND DACE_GENERATED_HOST_FILES)
  set_source_files_properties(${DACE_GENERATED_HOST_FILES} PROPERTIES
                              COMPILE_OPTIONS "-iquote;${DACE_PCH_DIR};-include;dace/dace.h")
endif()

# Internal dependencies
set(DACE_RUNTIME_DIR ${CMAKE_SOURCE_DIR}/../runtime)
include_directories(${DACE_RUNTIME_DIR}/include)

# Global DaCe external dependencies
find_package(Threads REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)
# FindOpenMP links the runtime only as a detected library, and a configure that already had -fopenmp in
# CMAKE_CXX_FLAGS detects none: a later build reusing it, under other flags, linked no runtime at all.
if(NOT MSVC)
  set_property(TARGET OpenMP::OpenMP_CXX APPEND
               PROPERTY INTERFACE_LINK_OPTIONS "$<$<LINK_LANGUAGE:CXX>:SHELL:${OpenMP_CXX_FLAGS}>")
endif()

list(APPEND DACE_LIBS Threads::Threads)
list(APPEND DACE_LIBS OpenMP::OpenMP_CXX)

add_definitions(-DDACE_BINARY_DIR=\"${CMAKE_BINARY_DIR}\")

if(DACE_ENABLE_MPI)
  find_package(MPI REQUIRED)
  list(APPEND DACE_LIBS MPI::MPI_CXX)
endif()

if(DACE_ENABLE_CUDA)
  set(CUDAToolkit_ROOT ${CUDA_TOOLKIT_ROOT_DIR})

  find_package(CUDAToolkit REQUIRED)
  # Device code follows the host standard: the two share headers, so a mismatch is an ODR violation.
  set(CMAKE_CUDA_STANDARD ${DACE_CPP_STANDARD})
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  # Relocatable device code: ptxas compiles the memory-bound loops of a kernel better than in a whole program (two-pass
  # maximum filter on an RTX 3090 with CUDA 12.9: 40 ms a kernel against 61 ms), and a warp shuffle runs as fast
  set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
  # Device code calls host constexpr functions (std::numeric_limits and friends). Here rather than in
  # the configurable nvcc arguments, since overriding those must not turn it off.
  string(APPEND CMAKE_CUDA_FLAGS " --expt-relaxed-constexpr")

  # CMake 3.24: set_property(TARGET tgt PROPERTY CUDA_ARCHITECTURES native)
  # Recomputed on every configure. A CACHE entry here pinned the FIRST configure's choice: a later
  # compiler.cuda.cuda_arch reached this file, got reported in the message, and was then ignored,
  # so the only way to change the architecture of an existing build folder was to delete it.
  if (DACE_CUDA_ARCHITECTURES_DEFAULT)
    set(LOCAL_CUDA_ARCHITECTURES "${DACE_CUDA_ARCHITECTURES_DEFAULT}")
    message(STATUS "Compiling for CUDA architectures: ${LOCAL_CUDA_ARCHITECTURES}")
  else()
    set(LOCAL_CUDA_ARCHITECTURES "native")
    message(STATUS "No CUDA architecture provided, using native.")
  endif()

  set(CMAKE_CUDA_ARCHITECTURES "${LOCAL_CUDA_ARCHITECTURES}")

  # The CUDA target forwards the same host compiler the CPU target pins as CMAKE_CXX_COMPILER.
  # nvcc only honors one chosen BEFORE the language is enabled, so this cannot move below.
  if(CUDA_HOST_COMPILER)
    set(CMAKE_CUDA_HOST_COMPILER "${CUDA_HOST_COMPILER}")
  endif()

  enable_language(CUDA)
  list(APPEND DACE_LIBS CUDA::cudart CUDA::nvtx3)
  add_definitions(-DWITH_CUDA)

  if (MSVC_IDE)
    if (${CMAKE_VERSION} VERSION_LESS "3.15.0")
      message("WARNING: CMake versions older than 3.15 are known to cause issues with CUDA builds on Windows.")
    endif()
    cmake_policy(SET CMP0091 NEW)
  endif()
endif()

if(DACE_ENABLE_HIP)
  add_definitions(-DWITH_CUDA)
  add_definitions(-DWITH_HIP)

  # Load once to find HIP path... (due to some issue in FindHIP.cmake)
  find_package(HIP REQUIRED)
  get_filename_component(HIP_PATH "${HIP_HIPCC_EXECUTABLE}" DIRECTORY)
  set(HIP_PATH "${HIP_PATH}/..")
  get_filename_component(HIP_PATH "${HIP_PATH}" ABSOLUTE)
  set(CMAKE_MODULE_PATH "${HIP_PATH}/cmake;${HIP_PATH}/hip/cmake" ${CMAKE_MODULE_PATH})
  # ...Then load again to get the macros
  find_package(HIP REQUIRED)

  # Add libraries such as hipBLAS
  link_directories(${HIP_PATH}/../lib)
  if(ROCM_PATH)
    find_path(ROCTX_INCLUDE_DIR roctx.h HINTS ${ROCM_PATH}/include/roctracer ${ROCM_PATH}/roctracer/include)
    if(NOT ROCTX_INCLUDE_DIR)
      message(WARNING "Could not find roctx.h in ${ROCM_PATH}/include/roctracer or ${ROCM_PATH}/roctracer/include")
    endif()
  endif()
  if(ROCM_PATH AND ROCTX_INCLUDE_DIR)
    find_path(ROCTX_LIBRARY_DIR "libroctx64.so" HINTS ${ROCM_PATH}/lib)
    if(NOT ROCTX_LIBRARY_DIR)
      message(WARNING "Could not find libroctx64.so in ${ROCM_PATH}/lib")
    else()
      list(APPEND DACE_LIBS "-lroctx64 -L${ROCTX_LIBRARY_DIR}")
      include_directories(SYSTEM ${ROCTX_INCLUDE_DIR})
    endif()
  endif()
endif()

# Function for performing deferred variable expansion
function(expand_deferred_variables VAR_NAME)
  string(REGEX MATCHALL "_DACE_CMAKE_EXPAND{([^}]+)}" EXPAND_VARS
         "${${VAR_NAME}}")
  string(REPLACE " " ";" EXPAND_VARS "${EXPAND_VARS}")
  foreach(EXPAND_VAR ${EXPAND_VARS})
      # Extract only the variable name
      string(REGEX REPLACE "_DACE_CMAKE_EXPAND{(.+)}" "\\1"
             EXPAND_VAR ${EXPAND_VAR})
      # Now expand the variable and substitute it back into the original
      # variable
      string(REGEX REPLACE "_DACE_CMAKE_EXPAND{${EXPAND_VAR}}"
             "${${EXPAND_VAR}}" ${VAR_NAME} ${${VAR_NAME}})
  endforeach()
  # Have to explicitly set parent scope, otherwise this will have no effect
  set(${VAR_NAME} ${${VAR_NAME}} PARENT_SCOPE)
endfunction()

# Environment-specified external dependencies
if (DEFINED DACE_ENV_MINIMUM_VERSION AND ${CMAKE_VERSION} VERSION_LESS ${DACE_ENV_MINIMUM_VERSION})
  message(FATAL_ERROR "Packages require CMake version >= ${DACE_ENV_MINIMUM_VERSION}.")
endif()
# Include any CMake files specified
foreach(CMAKE_FILE ${DACE_ENV_CMAKE_FILES})
  include(${CMAKE_FILE})
endforeach()
# Hideous way of "zipping" keys and values passed separately. Couldn't find a
# better way of doing this in CMake.
list(LENGTH DACE_ENV_VAR_KEYS NUM_ENV_VARS)
math(EXPR VARS_END "${NUM_ENV_VARS}-1")
if(${NUM_ENV_VARS} GREATER 0)
  foreach(i RANGE ${VARS_END})
    list(GET DACE_ENV_VAR_KEYS ${i} KEY)
    list(GET DACE_ENV_VAR_VALUES ${i} VAL)
    expand_deferred_variables(VAL)
    set(${KEY} ${VAL})
  endforeach()
endif()
string(REPLACE "_DACE_CMAKE_EXPAND" "$" DACE_ENV_PACKAGES "${DACE_ENV_PACKAGES}")
string(REPLACE " " ";" DACE_ENV_PACKAGES "${DACE_ENV_PACKAGES}")
foreach(PACKAGE_NAME ${DACE_ENV_PACKAGES})
  find_package(${PACKAGE_NAME} REQUIRED)
  if(PACKAGE_NAME STREQUAL "MPI")
    list(APPEND DACE_LIBS MPI::MPI_CXX)
  endif()
endforeach()
# Un-escape and expand environment arguments, now that packages have been found
foreach(VAR_NAME DACE_ENV_INCLUDES DACE_ENV_LIBRARIES DACE_ENV_COMPILE_FLAGS
                 DACE_ENV_LINK_FLAGS DACE_ENV_VAR_VALUES)
    expand_deferred_variables(${VAR_NAME})
endforeach()
# Now evaluate variables again, in case some of them contained unexpanded
# values depending on packages
if(${NUM_ENV_VARS} GREATER 0)
  foreach(i RANGE ${VARS_END})
    list(GET DACE_ENV_VAR_KEYS ${i} KEY)
    list(GET DACE_ENV_VAR_VALUES ${i} VAL)
    set(${KEY} ${VAL})
  endforeach()
endif()
# Configure specified include directories, libraries, and flags
string(REPLACE "_DACE_CMAKE_EXPAND" "$" DACE_ENV_INCLUDES "${DACE_ENV_INCLUDES}")
string(REPLACE "_DACE_CMAKE_EXPAND" "$" DACE_ENV_LIBRARIES "${DACE_ENV_LIBRARIES}")
string(REPLACE " " ";" DACE_ENV_INCLUDES "${DACE_ENV_INCLUDES}")
string(REPLACE " " ";" DACE_ENV_LIBRARIES "${DACE_ENV_LIBRARIES}")
include_directories(${DACE_ENV_INCLUDES})
set(DACE_LIBS ${DACE_LIBS} ${DACE_ENV_LIBRARIES})
string(REPLACE "_DACE_CMAKE_EXPAND" "$" DACE_ENV_LINK_FLAGS "${DACE_ENV_LINK_FLAGS}")
string(REPLACE "_DACE_CMAKE_EXPAND" "$" DACE_ENV_COMPILE_FLAGS "${DACE_ENV_COMPILE_FLAGS}")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${DACE_ENV_COMPILE_FLAGS}")
set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} ${DACE_ENV_LINK_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${DACE_ENV_LINK_FLAGS}")
set(CMAKE_STATIC_LINKER_FLAGS "${CMAKE_STATIC_LINKER_FLAGS} ${DACE_ENV_LINK_FLAGS}")
set(CMAKE_MODULE_LINKER_FLAGS "${CMAKE_MODULE_LINKER_FLAGS} ${DACE_ENV_LINK_FLAGS}")


# Create HIP object files
if(DACE_ENABLE_HIP)
  enable_language(HIP)

  # As for CUDA above: device and host share headers, so they must agree on the standard. hipcc would
  # otherwise fall back to its own default, currently gnu++17.
  set(CMAKE_HIP_STANDARD ${DACE_CPP_STANDARD})
  set(CMAKE_HIP_STANDARD_REQUIRED ON)

  # Get local AMD architectures
  if (DEFINED LOCAL_HIP_ARCHITECTURES)
    message(STATUS "Use cached HIP architectures: '${DACE_HIP_ARCHITECTURES_DEFAULT}'")

  elseif(DACE_HIP_ARCHITECTURES_DEFAULT)
    message(STATUS "Use explicitly passed HIP architectures '${DACE_HIP_ARCHITECTURES_DEFAULT}'")
    set(LOCAL_HIP_ARCHITECTURES "${DACE_HIP_ARCHITECTURES_DEFAULT}" CACHE STRING "Specified HIP architecture for compilation")

  else()
    # Compile and run a test program to get the HIP architecture.
    # TODO: Remove once `native` can be used.
    execute_process(
      COMMAND ${HIP_HIPCC_EXECUTABLE} "${CMAKE_SOURCE_DIR}/tools/get_hip_arch.cpp" -o "${CMAKE_CURRENT_BINARY_DIR}/hiparch"
      OUTPUT_VARIABLE _arch_compout RESULT_VARIABLE _arch_res)
    if(_arch_res EQUAL 0)
      execute_process(COMMAND "${CMAKE_CURRENT_BINARY_DIR}/hiparch"
      OUTPUT_VARIABLE _arch_out
      RESULT_VARIABLE _arch_runres)
    endif()

    if((_arch_res EQUAL 0) AND (_arch_runres EQUAL 0))
      string(REGEX REPLACE "\n" ";" _arch_out "${_arch_out}")
      list(GET _arch_out -1 _local_arch)
      string(REGEX REPLACE " " ";" _local_arch "${_local_arch}")
      set(LOCAL_HIP_ARCHITECTURES "${_local_arch}" CACHE STRING "Detected local AMD GPUs for compilation")
      message(STATUS "Local AMD HIP architectures detected: ${LOCAL_HIP_ARCHITECTURES}")
    else()
      if(_arch_res EQUAL 0)
        set(LOCAL_HIP_ARCHITECTURES "" CACHE STRING "Detected local AMD GPUs for compilation")
      else()
        set(LOCAL_HIP_ARCHITECTURES "${DACE_HIP_ARCHITECTURES_DEFAULT}" CACHE STRING "Detected local GPUs for compilation")
      message(STATUS "No local HIP-capable GPUs found. Using default: ${DACE_HIP_ARCHITECTURES_DEFAULT}")
      endif()
    endif()
  endif()

  # Add flags to compile for local AMD architectures
  set(CMAKE_HIP_ARCHITECTURES "${LOCAL_HIP_ARCHITECTURES}")

  # Add include directories for other files
  set(DACE_LIBS ${DACE_LIBS} hip::host)

  set_source_files_properties(${DACE_HIP_FILES} PROPERTIES HIP_SOURCE_PROPERTY_FORMAT 1)
  set_source_files_properties(${DACE_HIP_FILES} PROPERTIES LANGUAGE HIP)
  set(DACE_OBJECTS ${DACE_OBJECTS} ${DACE_HIP_FILES})
endif() # DACE_ENABLE_HIP

# Auxiliary source files contributed by library environments (e.g. nvcc-compiled
# ``.cu`` wrappers for libnodes whose host-side tasklet cannot directly emit a
# CUDA kernel launch). Anything ending in ``.cu`` here also implies the SDFG
# wants CUDA enabled.
string(REPLACE ";" " " DACE_ENV_AUXILIARY_SOURCES_NORMALISED "${DACE_ENV_AUXILIARY_SOURCES}")
separate_arguments(DACE_ENV_AUXILIARY_SOURCES_LIST UNIX_COMMAND "${DACE_ENV_AUXILIARY_SOURCES_NORMALISED}")
foreach(AUX_FILE ${DACE_ENV_AUXILIARY_SOURCES_LIST})
  if(AUX_FILE STREQUAL "")
    continue()
  endif()
  if(AUX_FILE MATCHES "\\.cu$")
    if(NOT DACE_ENABLE_CUDA)
      set(DACE_ENABLE_CUDA ON)
    endif()
    set_source_files_properties("${AUX_FILE}" PROPERTIES LANGUAGE CUDA)
  endif()
  list(APPEND DACE_CPP_FILES "${AUX_FILE}")
endforeach()

# Additional target-specific CMake files
foreach(CMAKE_FILE ${DACE_CMAKE_FILES})
  include(${CMAKE_FILE})
endforeach()

# Create DaCe library file
add_library(${DACE_PROGRAM_NAME} SHARED ${DACE_CPP_FILES} ${DACE_OBJECTS})
target_link_libraries(${DACE_PROGRAM_NAME} PUBLIC ${DACE_LIBS})
if(DACE_ENABLE_HIP)
  # The host compiler links, so the program gets its OpenMP runtime only. Linked by ROCm's clang, or with clang's
  # implicit libraries, the forwarded -fopenmp brought in LLVM's libomp beside the host compiler's libgomp, and the
  # host code's GOMP calls bound to it.
  set_property(TARGET ${DACE_PROGRAM_NAME} PROPERTY LINKER_LANGUAGE CXX)
  list(REMOVE_ITEM CMAKE_HIP_IMPLICIT_LINK_LIBRARIES omp)
endif()

# Standard C++, not the GNU dialect: CXX_STANDARD on its own emits -std=gnu++NN, which accepts
# extensions that Clang then rejects.
set_property(TARGET ${DACE_PROGRAM_NAME} PROPERTY CXX_STANDARD ${DACE_CPP_STANDARD})
# Forbids silent decay below the required standard (e.g. falling back to an older compiler default).
set_property(TARGET ${DACE_PROGRAM_NAME} PROPERTY CXX_STANDARD_REQUIRED ON)
set_property(TARGET ${DACE_PROGRAM_NAME} PROPERTY CXX_EXTENSIONS OFF)

# Optional additive static archive (lib<name>.a) built from the same sources as the shared library.
# Opt-in via compiler.static_archive; the .so is untouched.
if (DACE_STATIC_ARCHIVE)
    add_library(${DACE_PROGRAM_NAME}_static STATIC ${DACE_CPP_FILES} ${DACE_OBJECTS})
    target_link_libraries(${DACE_PROGRAM_NAME}_static PUBLIC ${DACE_LIBS})
    # The archive is meant to be linked INTO a shared library, so it must be position-independent.
    set_property(TARGET ${DACE_PROGRAM_NAME}_static PROPERTY POSITION_INDEPENDENT_CODE ON)
    set_property(TARGET ${DACE_PROGRAM_NAME}_static PROPERTY OUTPUT_NAME ${DACE_PROGRAM_NAME})
    set_property(TARGET ${DACE_PROGRAM_NAME}_static PROPERTY CXX_STANDARD ${DACE_CPP_STANDARD})
    set_property(TARGET ${DACE_PROGRAM_NAME}_static PROPERTY CXX_STANDARD_REQUIRED ON)
    set_property(TARGET ${DACE_PROGRAM_NAME}_static PROPERTY CXX_EXTENSIONS OFF)
endif()

# Create DaCe loader stub
add_library(dacestub_${DACE_PROGRAM_NAME} SHARED "${CMAKE_SOURCE_DIR}/tools/dacestub.cpp")
target_link_libraries(dacestub_${DACE_PROGRAM_NAME} Threads::Threads OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})

# Windows-specific fixes
if (MSVC_IDE)
    # Copy output DLL from the "Debug" and "Release" directories CMake adds
    # NOTE: The "|| (exit 0)" is added because copy sometimes fails due to the
    # stub library being already loaded.
    add_custom_target(CopyDLL ALL
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_FILE:${DACE_PROGRAM_NAME}> "${CMAKE_BINARY_DIR}/lib${DACE_PROGRAM_NAME}.dll"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_FILE:dacestub_${DACE_PROGRAM_NAME}> "${CMAKE_BINARY_DIR}/libdacestub_${DACE_PROGRAM_NAME}.dll" || (exit 0)
        DEPENDS ${DACE_PROGRAM_NAME}
        COMMENT "Copying binaries" VERBATIM)

    set_property(TARGET ${DACE_PROGRAM_NAME} PROPERTY
                 MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
