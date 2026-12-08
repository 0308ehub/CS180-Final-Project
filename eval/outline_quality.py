from __future__ import annotations

from pathlib import Path

import pandas as pd

from _common import arguments, output_dir, write_json
from tcm.evaluation import wilson_interval


def main() -> None:
    args, cfg = arguments("Summarize outline audit")
    path = Path(cfg["labels"]["audit_path"])
    result = {"status": "no labels yet", "target": cfg["evaluation"]["outline_quality_target"]}
    if path.exists():
        labels = pd.read_csv(path)
        labels = labels[labels.label.isin(["clean", "bad"])]
        if len(labels):
            clean = int((labels.label == "clean").sum())
            low, high = wilson_interval(clean, len(labels))
            result = {
                "status": "ok",
                "clean": clean,
                "total": len(labels),
                "clean_share": clean / len(labels),
                "ci_method": "Wilson 95%",
                "ci_95": [low, high],
                "target": cfg["evaluation"]["outline_quality_target"],
            }
    write_json(output_dir(cfg, args.run) / "outline_quality.json", result)


if __name__ == "__main__":
    main()
