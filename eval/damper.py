"""Check the damper separately for every size, including the filtered control."""

from replay import OUT, SIZES, OutlineDatabase, evaluate, load_config, masks_for, normalize, read_clip, scores
import json

import numpy as np
import pandas as pd


def main():
    cfg = load_config("config.yaml")
    info = json.loads((OUT / "holds.json").read_text())
    clip = info["clip"]
    frames, _ = read_clip(clip)
    masks = masks_for(clip, frames, cfg)
    queries = np.array(
        [normalize(mask, cfg) if mask.any() else np.zeros((128, 128), np.uint8) for mask in masks[:, -1]]
    )
    rows = []
    for name in ["replay", "dedup"] + [f"mirror{k}" for k in SIZES]:
        db = OutlineDatabase(cfg, name)
        matrix = scores(queries, db.arrays["masks"])
        for gain in [0, cfg["app"]["live"]["min_score_gain"]]:
            result, trace = evaluate(matrix, info["inclusive"], gain)
            ids = trace.loc[trace.hold & (trace["index"] >= 0), "index"].unique()
            rows.append(
                dict(
                    library=name,
                    gain=gain,
                    labels=db.meta.species.nunique(),
                    displayed_photos=len(ids),
                    **result,
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "damper.csv", index=False)


if __name__ == "__main__":
    main()
