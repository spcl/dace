# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Main's module and name for :class:`FuseMaps`, so code written against main (dace-fortran) imports it here too."""

from dace import properties
from dace.transformation import transformation
from dace.transformation.passes.fuse_maps import FuseMaps


@properties.make_properties
@transformation.explicit_cf_compatible
class FullMapFusion(FuseMaps):
    """:class:`FuseMaps` under main's name. A class of its own, because pipelines name the results and options of a
    pass after its class (``pass_options={"FullMapFusion.only_toplevel_maps": True}``)."""
