import sys
from importlib import import_module

if sys.platform == "darwin" and any(
    "multiprocessing.forkserver" in arg and "ray.dashboard" in arg
    for arg in sys.orig_argv
):
    import_module("pyarrow")
