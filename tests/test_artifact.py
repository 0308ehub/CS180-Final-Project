"""Check the shipped results directly, without the ignored training and replay caches."""

import base64
import json
from html.parser import HTMLParser
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs"
OUT = SITE / "replay"


def test_published_assets_exist():
    class Links(HTMLParser):
        def handle_starttag(self, tag, attrs):
            for key, url in attrs:
                if key not in ("src", "href", "poster", "data-film") or url.startswith(("https://", "#")):
                    continue
                path = OUT / url if key == "data-film" else SITE / url
                assert path.is_file() and path.stat().st_size > 0, path

    Links().feed((SITE / "index.html").read_text())
    for file in OUT.glob("*.mp4"):
        assert file.stat().st_size < 20_000_000
        for path in (file, file.with_suffix(".webm")):
            assert path.is_file()
            video = cv2.VideoCapture(str(path))
            assert video.isOpened(), path
            expected = {"walk": 1488, "classroom": 37}.get(file.stem, 150)
            assert round(video.get(cv2.CAP_PROP_FRAME_COUNT)) == expected, path
            assert video.read()[0], path
            video.release()


def test_replay_summary_from_traces():
    info = json.loads((OUT / "holds.json").read_text())
    windows = info["inclusive"]
    held = np.concatenate([np.arange(a, b + 1) for a, b in windows])
    for row in pd.read_csv(OUT / "metrics.csv").itertuples():
        trace = pd.read_csv(OUT / f"row{row.row}.csv")
        assert trace.frame.tolist() == list(range(info["frames"]))
        np.testing.assert_array_equal(trace.index[trace.hold], held)
        assert len(held) == row.held
        assert len(held) - len(windows) == row.pairs
        assert row.switches == sum(
            np.count_nonzero(np.diff(trace["index"].values[a : b + 1])) for a, b in windows
        )
        for field, value in [("shown", row.shown_iou), ("top", row.top_iou), ("gap", row.gap)]:
            assert abs(trace[field][held].mean() - value) < 0.000006
        assert (trace.shown <= trace.top).all()
        assert ((trace.top - trace.shown) <= row.gain + 1e-6).all()


def test_browser_and_cpu_library_agree_on_all_recorded_queries():
    def unpack(data):
        return np.unpackbits(np.frombuffer(base64.b64decode(data), np.uint8)).reshape(128, 128)

    script = (SITE / "lab/masks.js").read_text()
    library = json.loads(script.removeprefix("const library = ").strip().rstrip(";"))
    masks = np.load(ROOT / "space/library.npz")["masks"]
    np.testing.assert_array_equal(masks, np.stack([unpack(a["bits"]) for a in library["animals"]]))
    trace = pd.read_csv(OUT / "row5.csv")
    items = json.loads((ROOT / "space/animals.json").read_text())
    assert len(items) == len(masks) == 50
    assert len(library["queries"]) == len(trace)
    for item, animal in zip(items, library["animals"]):
        src = ROOT / "space" / item["path"]
        assert src.read_bytes() == (SITE / "lab" / animal["photo"]).read_bytes()
        assert item["id"] == animal["id"]
        with Image.open(src) as image:
            image.verify()
    for i, encoded in enumerate(library["queries"]):
        query = unpack(encoded)
        scores = []
        for q in (query, query[:, ::-1]):
            scores.append((masks & q).sum((1, 2)) / (masks | q).sum((1, 2)))
        winning = np.maximum(*scores)
        assert trace["index"][i] == winning.argmax()
        assert abs(trace.shown[i] - winning.max()) < 1e-6
        assert trace.mirrored[i] == (scores[1].max() > scores[0].max())
