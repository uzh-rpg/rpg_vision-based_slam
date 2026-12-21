"""Run an upstream script unchanged, with a fixed NumPy seed and optional flag overrides.

    python2 run_upstream.py [--seed N] [--set-str-flag NAME=VALUE] <script.py> [script flags ...]

--seed N            seeds numpy.random before the script runs (make_global_measurements_euroc.py draws
                    the simulated GPS noise from the unseeded global generator).
--set-str-flag N=V  imports the script as a module, parses its absl flags, sets flag N to the *string*
                    V and calls its run(). extract_traj_estimate_from_colmap_euroc.py compares the
                    integer flag colmap_model_id with the strings '0' / '1', so with any integer value
                    model_dir is never set; passing colmap_model_id=0 as a string takes the intended path.
Without --set-str-flag the script is run as __main__ (runpy), exactly as from the command line.
"""
import imp
import os
import runpy
import sys

import numpy as np


def main():
    args = sys.argv[1:]
    seed = None
    overrides = []
    while args and args[0].startswith('--'):
        opt = args.pop(0)
        if opt == '--seed':
            seed = int(args.pop(0))
        elif opt == '--set-str-flag':
            overrides.append(args.pop(0).split('=', 1))
        else:
            raise SystemExit('unknown option ' + opt)
    script = os.path.abspath(args[0])
    sys.argv = [script] + args[1:]
    sys.path.insert(0, os.path.dirname(script))
    if seed is not None:
        np.random.seed(seed)
    if not overrides:
        runpy.run_path(script, run_name='__main__')
        return
    module = imp.load_source('upstream_script', script)
    flag_values = module.flags.FLAGS
    sys.argv = flag_values(sys.argv)
    for name, value in overrides:
        setattr(flag_values, name, value)
    module.run()


if __name__ == '__main__':
    main()
