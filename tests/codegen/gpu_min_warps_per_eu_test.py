# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

import pytest

import dace


@pytest.mark.gpu
def test_min_warps_per_eu() -> None:

    @dace.program
    def prog(a: dace.float64[100, 20] @ dace.StorageType.GPU_Global) -> None:
        for i, j in dace.map[0:100, 0:20] @ dace.ScheduleType.GPU_Device:
            a[i, j] = 1

    sdfg = prog.to_sdfg()
    for n, _ in sdfg.all_nodes_recursive():
        if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dace.ScheduleType.GPU_Device:
            mapentry = n

    assert "__launch_bounds__(32)" in sdfg.generate_code()[1].code
    mapentry.map.schedule = mapentry.map.schedule.replace(min_warps_per_eu=4)
    assert (
        "__launch_bounds__(32,4)" in sdfg.generate_code()[1].code
        and "__launch_bounds__(32)" not in sdfg.generate_code()[1].code
    )


if __name__ == "__main__":
    test_min_warps_per_eu()
