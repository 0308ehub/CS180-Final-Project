from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd

from _common import arguments, output_dir


def main() -> None:
    args, cfg = arguments("Build filter funnel table and plot")
    out = output_dir(cfg, args.run)
    rows = []
    for dataset in cfg["app"]["datasets"]:
        path = out / f"funnel_{dataset}.json"
        if not path.exists():
            continue
        for item in json.loads(path.read_text()):
            rows.append({"dataset": dataset, **item})
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "funnel.csv", index=False)
    if frame.empty:
        return
    figure, axes = plt.subplots(1, frame.dataset.nunique(), figsize=(7.5 * frame.dataset.nunique(), 6), squeeze=False)
    for axis, (dataset, group) in zip(axes[0], frame.groupby("dataset", sort=False)):
        bars = axis.barh(range(len(group)), group["count"], color="#3977a8")
        axis.set_yticks(range(len(group)), group["stage"])
        axis.invert_yaxis()
        axis.set_title(dataset)
        axis.set_xlabel("frames / outlines")
        if group["count"].max() / max(group["count"].min(), 1) > 20:
            axis.set_xscale("log")
        axis.bar_label(bars, labels=[f"{value:,}" for value in group["count"]], padding=3)
        axis.margins(x=0.18)
    figure.tight_layout()
    (out / "figures").mkdir(parents=True, exist_ok=True)
    figure.savefig(out / "figures" / "filter_funnel.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
