"""Parse time of a loop nest of a given depth, in which each level rebinds one scalar to another type.

    python loop_depth_parse_time.py 4 6 8 10           # both frontends
"""
import importlib.util
import os
import sys
import tempfile
import time
import warnings

import dace
import numpy as np


def make(depth, directory):
    """Writes a function with ``depth`` nested loops to a module in ``directory`` and returns the function."""
    name = 'nest%d' % depth
    src = 'def %s(A):\n    s = 0.0\n' % name
    for d in range(depth):
        ind = '    ' * (d + 1)
        src += ind + 'x%d = 0\n' % d + ind + 'for i%d in range(2):\n' % d + ind + '    x%d = x%d + 0.5\n' % (d, d)
    src += '    ' * (depth + 1) + 's += A[0] * (' + ' + '.join('x%d' % d for d in range(depth)) + ')\n    return s\n'
    path = os.path.join(directory, name + '_module.py')
    with open(path, 'w') as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(name + '_module', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return getattr(module, name)


def parse_time(depth, directory):
    """Seconds to parse the loop nest with the current configuration, without simplification and compilation."""
    function = make(depth, directory)
    start = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        dace.program(function).to_sdfg(np.ones(4), simplify=False)
    return time.time() - start


if __name__ == '__main__':
    for nextgen in (True, False):
        for depth in map(int, sys.argv[1:]):
            with dace.config.set_temporary('frontend', 'use_nextgen', value=nextgen):
                with tempfile.TemporaryDirectory() as directory:
                    label = '%s depth %d' % ('nextgen' if nextgen else 'classic', depth)
                    try:
                        print('%s parse %.2fs' % (label, parse_time(depth, directory)), flush=True)
                    except Exception as e:
                        print(label, 'ERR', type(e).__name__, str(e)[:100], flush=True)
