"""Run from inside space/. Downloads models on first use."""

import json
import platform
import time

import numpy as np
from PIL import Image

from app import ROOT, find_match

examples = [np.asarray(Image.open(path)) for path in sorted((ROOT / "examples").glob("*.png"))]
times = []
for i, rgb in enumerate([examples[0]] + examples * 2):
    start = time.perf_counter()
    result = find_match(rgb)
    times.append(round(time.perf_counter() - start, 3))
    print(i, times[-1], result[-1], flush=True)
print(
    json.dumps(
        dict(platform=platform.platform(), cold=times[0], warm=times[1:], median=float(np.median(times[1:]))),
        indent=2,
    )
)
