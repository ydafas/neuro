"""How long the GPU takes to get each map ready (what happens between "map recognised" and "hunt started").

    .venv\\Scripts\\python tools\\gpu_check.py 40 1000 50

Prints the GPU, then per map: mob types, poses, the padded template size, and the seconds for loading, the first
whole-screen search and the tracker warm-up (cudnn.benchmark times every convolution shape once). Needs no game.
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ASSETS = ROOT / "assets" / "mcw"


def main(maps):
    import torch
    from maplebrain.perception.gpu_sprites import GpuSpriteDetector
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GB, torch {torch.__version__}, "
              f"cuDNN {torch.backends.cudnn.version()}")
    else:
        print("No CUDA GPU: everything runs on the CPU (slow)")
    for m in maps:
        t0 = time.perf_counter()
        g = GpuSpriteDetector.for_map(m, ASSETS)
        t1 = time.perf_counter()
        g.find(np.zeros((768, 1366, 3), np.uint8))
        t2 = time.perf_counter()
        warm = g.warm_near(occluded=True)
        t3 = time.perf_counter()
        g.find(np.full((768, 1366, 3), 90, np.uint8))
        t4 = time.perf_counter()
        print(f"map {m}: {len(g.mob_ids)} mob types, {g.K} live poses (padded {g.H}x{g.W} at half size), "
              f"{len(g.near_items)} tracker poses (padded {g.Hn}x{g.Wn}) | load {t1 - t0:.1f}s, first search "
              f"{t2 - t1:.1f}s, tracker warm-up {warm:.1f}s, one search after {1000 * (t4 - t3):.0f} ms | "
              f"total {t3 - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [40, 1000])
