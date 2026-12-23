// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * Stub library that can load other libraries for use in as DaCe programs
 **/

#ifdef _WIN32
#include <windows.h>
#define DACE_EXPORTED extern "C" __declspec(dllexport)
#else
#include <dlfcn.h>
#define DACE_EXPORTED extern "C"
#endif

#ifdef _WIN32
// Workaround (see unload_library), guarded with its only use.
#ifdef _OPENMP
#include <omp.h>
#endif
#endif

// Loads a library and returns a handle to it, or NULL if there was an error
// NOTE: On Windows, path must be given as a Unicode string (UTF-16, or
//       ctypes.c_wchar_p)
DACE_EXPORTED void *load_library(const char *filename) {
    if (!filename)
        return nullptr;

    void *hLibrary = nullptr;

#ifdef _WIN32
    hLibrary = (void *)LoadLibraryW((const wchar_t *)filename);
#else
    hLibrary = dlopen(filename, RTLD_LOCAL | RTLD_NOW);
#endif

    return hLibrary;
}

// Returns 1 if the library is already loaded, 0 if not, or -1 on error
DACE_EXPORTED int is_library_loaded(const char *filename) {
    if (!filename)
        return -1;

    void *hLibrary = nullptr;

#ifdef _WIN32
    // GetModuleHandleW does not increment the module's reference count, so there is nothing to give
    // back here.
    hLibrary = (void *)GetModuleHandleW((const wchar_t *)filename);
    if (hLibrary)
        return 1;
#else
    hLibrary = dlopen(filename, RTLD_LOCAL | RTLD_NOW | RTLD_NOLOAD);
    if (hLibrary) {
        // RTLD_NOLOAD still takes a reference on a library that IS loaded, and this function only
        // answers a question. Leaking it here pins the library for the lifetime of the process: a
        // later dlopen of the same path then hands back the object already mapped instead of the file
        // just rebuilt, so a program silently runs the code of whichever same-named program was
        // compiled before it.
        dlclose(hLibrary);
        return 1;
    }
#endif

    return 0;
}

// Loads a library function and returns a pointer, or NULL if it was not found
DACE_EXPORTED void *get_symbol(void *hLibrary, const char *symbol) {
    if (!hLibrary || !symbol)
        return nullptr;

    void *sym = nullptr;

#ifdef _WIN32
    sym = GetProcAddress((HMODULE)hLibrary, symbol);
#else
    sym = dlsym(hLibrary, symbol);
#endif

    return sym;
}

// Loads a library and returns a handle to it, or NULL if there was an error
// NOTE: On Windows, path must be given as a Unicode string (UTF-16, or
//       ctypes.c_wchar_p)
DACE_EXPORTED void unload_library(void *hLibrary) {
    if (!hLibrary)
        return;

    // Workaround so that OpenMP does not go ballistic when calling dlclose(): the runtime must be live
    // and must outlive the library.
#ifdef _WIN32
#ifdef _OPENMP
    omp_get_max_threads();
#endif
    FreeLibrary((HMODULE)hLibrary);
#else
    // The runtime is the one the LIBRARY links, found through the library rather than linked into the
    // stub: a strong reference made a stub whose link line lacked the runtime fail to load on
    // "undefined symbol: omp_get_max_threads". Pinned with RTLD_NODELETE, which is what a runtime on
    // the stub's own link line used to guarantee; without it dlclose unmaps the runtime under its threads.
    if (void *query = dlsym(hLibrary, "omp_get_max_threads")) {
        reinterpret_cast<int (*)()>(query)();
        Dl_info owner;
        if (dladdr(query, &owner) && owner.dli_fname)
            dlopen(owner.dli_fname, RTLD_NOW | RTLD_NODELETE);
    }
    // Other libraries that must outlive the program are pinned the same way:
    // - the GPU runtime: unmapped with the last library that loaded it, HIP/HSA cannot start again in this
    //   process, so any later user (CuPy, the next program) finds no device.
    // - mimalloc: it registers a destructor for every thread that allocated, and does not take it back when it is
    //   unmapped. The next OpenMP pool thread to exit, when a team shrinks, would call into unmapped memory.
    const char *kept_symbols[] = {"hipGetDevice", "cudaGetDevice", "mi_malloc_aligned"};
    for (const char *kept_symbol : kept_symbols) {
        void *query = dlsym(hLibrary, kept_symbol);
        Dl_info owner;
        if (query && dladdr(query, &owner) && owner.dli_fname)
            dlopen(owner.dli_fname, RTLD_NOW | RTLD_NODELETE);
    }
    dlclose(hLibrary);
#endif
}
