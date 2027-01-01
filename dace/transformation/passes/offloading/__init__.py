# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Offloads an SDFG to the GPU. The files of this folder share these words:

* A *side* is the host or the device.
* A *container* is an array with storage of its own. Its *home* is the side where it is stored, and its *twin* is its
  copy on the other side.
* A *kernel* is a map or a library node that runs on the device. All other code is *host code*, including conditions
  and interstate edges.
* A *launching map* is a map on the host that only starts kernels or other work. It becomes a loop.
"""

from dace.transformation.passes.offloading.offload_to_gpu import OffloadToGPU
from dace.transformation.passes.offloading.prepare_for_offloading import PrepareForOffloading
