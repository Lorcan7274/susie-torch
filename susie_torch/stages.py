import sys
import time
from contextlib import contextmanager

import torch

try:
    import resource
except ImportError:  # Windows
    resource = None

# Set to True to reset the process's peak-memory counter at each step, so that each step reports its own peak;
# the command line's --stats and the benchmarks do.
RESET_HOST_PEAK = False


def host_peak_reset():
    """Reset the process's peak resident memory where asked to and Linux allows it; False otherwise."""
    if not RESET_HOST_PEAK:
        return False
    try:
        with open("/proc/self/clear_refs", "w") as fh:
            fh.write("5")
        return True
    except OSError:
        return False


def host_peak_gib():
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    if resource is None:
        return float("nan")
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**30 if sys.platform == "darwin" else 2**20)


class Stages:
    """Wall time and peak memory of each named step of one fit."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.stats = {}

    @contextmanager
    def __call__(self, name):
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        resettable = host_peak_reset()
        start = time.perf_counter()
        yield
        if cuda:
            torch.cuda.synchronize(self.device)
        entry = {"seconds": time.perf_counter() - start, "peak_host_gib": host_peak_gib(),
                 "host_peak_is_per_stage": resettable}
        if cuda:
            entry["peak_device_gib"] = torch.cuda.max_memory_allocated(self.device) / 2**30
            entry["peak_device_reserved_gib"] = torch.cuda.max_memory_reserved(self.device) / 2**30
        self.stats[name] = entry
