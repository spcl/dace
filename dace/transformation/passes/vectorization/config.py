# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Overall configuration for the multi-dim tile-op vectorizer.

:class:`VectorizeConfig` bundles every vectorizer knob into one dataclass.
``__post_init__`` refuses a variant that is not a member of its enum.
"""

import dataclasses

from dace.dtypes import DeviceType
from dace.libraries.tileops.dispatch import TileGroup
from dace.transformation.passes.vectorization.enums import ISA, BranchMode, RemainderStrategy


@dataclasses.dataclass(slots=True)
class VectorizeConfig:
    """Every knob for :class:`VectorizeMultiDim`, grouped into one config object.

    :param widths: Per-dim tile widths, innermost-last (1..3 entries).
    :param target_isa: K=1 tile-op backend ISA.
    :param remainder_strategy: How a non-divisible map extent is tiled. ``None`` selects the device-specific default.
    :param branch_mode: How a same-write-set ``if/else`` lowers to a per-lane select.
    :param scalar_remainder_emit: ``"scalar"`` step-1 tail or ``"tile_k1"`` masked K=1 tile.
    :param expand_tile_nodes: Expand tile lib nodes to tasklets before returning.
        Default ``False``: left intact for inspection/further transformation, lowered
        later by the caller or ``compile()``.
    :param validate: Validate the SDFG once after the whole pipeline.
    :param validate_all: Also validate between every subpass.
    :param assume_even: Assume every tiled extent is divisible (skip the remainder). A constant extent shorter than its
        tile is still one masked tile.
    :param fuse_multiply_add: Fuse ``a*b + c`` into one FMA (native per ISA). Off by
        default: FMA rounds once vs. two roundings for separate ``*``/``+``, so results
        differ by up to 1 ULP from plain NumPy.
    :param device: Target device (CPU / GPU).
    :param tile_group: The threads a GPU tile node runs on. ``BLOCK`` (the GPU default) makes the tile the block's:
        ``widths`` are then the lanes each thread takes, and the tile is ``32 * num_warps`` times wider.
        A kernel whose tiles exceed the shared memory of a block (``compiler.cuda.max_shared_memory``) takes half
        the lanes until they fit, and one-thread tiles when two lanes do not. ``THREAD``
        is one thread's register tile of ``widths`` lanes. A CPU tile is one core's either way.
    :param num_warps: The warps of the thread block a ``BLOCK`` tile spreads over.
    :param tile_programs: Whether the kernel runs one program per map iteration over its whole ``BLOCK`` tile, as the
        Python tile dialects and CUDA Tile C++ do. Such a kernel keeps ``BLOCK`` tiles when it reduces into its output
        or holds a map, which the thread-block lowering runs per thread and so takes ``THREAD`` tiles for.
    """

    widths: tuple[int, ...]
    target_isa: ISA = ISA.AUTO
    remainder_strategy: RemainderStrategy | None = None
    branch_mode: BranchMode = BranchMode.MERGE
    scalar_remainder_emit: str = "scalar"
    expand_tile_nodes: bool = False
    validate: bool = True
    validate_all: bool = False
    assume_even: bool = False
    fuse_multiply_add: bool = False
    device: DeviceType = DeviceType.CPU
    tile_group: TileGroup = TileGroup.BLOCK
    num_warps: int = 4
    tile_programs: bool = False

    def __post_init__(self) -> None:
        for name, value, enum_cls in (
            ("target_isa", self.target_isa, ISA),
            ("branch_mode", self.branch_mode, BranchMode),
            ("tile_group", self.tile_group, TileGroup),
        ):
            if not isinstance(value, enum_cls):
                raise TypeError(f"VectorizeConfig.{name} must be a {enum_cls.__name__} member, got {value!r}")
        if self.remainder_strategy is not None and not isinstance(self.remainder_strategy, RemainderStrategy):
            raise TypeError(
                "VectorizeConfig.remainder_strategy must be a RemainderStrategy member or None, "
                f"got {self.remainder_strategy!r}"
            )
        self.widths = tuple(self.widths)
