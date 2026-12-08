from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from _common import arguments, output_dir, write_json
from tcm.database import OutlineDatabase
from tcm.descriptors import hu_descriptor
from tcm.dino import DinoEmbedder
from tcm.evaluation import perturb_mask


def evaluate(cfg: dict, run: str) -> dict:
    database = OutlineDatabase(cfg, run)
    rng = np.random.default_rng(cfg["seed"])
    count = min(cfg["evaluation"]["self_retrieval_samples"], len(database.meta))
    indices = rng.choice(len(database.meta), count, replace=False)
    queries = np.stack([perturb_mask(database.arrays["masks"][index], rng, cfg) for index in indices])
    embedder = DinoEmbedder(cfg)
    descriptors = {
        "iou": queries,
        "hu": np.stack([hu_descriptor(mask, cfg["descriptors"]["hu_epsilon"]) for mask in queries]),
        "dino": embedder.embed(queries),
    }
    results = {}
    for kind, values in descriptors.items():
        top1 = 0
        top5 = 0
        for source, query in zip(indices, values):
            found = database.search_descriptor(query, kind, 5)
            top1 += found[0].index == source
            top5 += any(item.index == source for item in found)
        results[kind] = {"top1": top1 / count, "top5": top5 / count, "n": count}
    best = max(results, key=lambda name: (results[name]["top1"], results[name]["top5"]))
    return {"status": "ok", "best": best, "descriptors": results}


def plot(result: dict, path) -> None:
    names = list(result["descriptors"])
    top1 = [result["descriptors"][name]["top1"] for name in names]
    top5 = [result["descriptors"][name]["top5"] for name in names]
    x = np.arange(len(names))
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.bar(x - 0.18, top1, 0.36, label="top-1", color="#3977a8")
    axis.bar(x + 0.18, top5, 0.36, label="top-5", color="#e27d45")
    axis.set_xticks(x, names)
    axis.set_ylim(0, 1)
    axis.set_ylabel("retrieval rate")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args, cfg = arguments("Perturbed-outline self retrieval")
    result = evaluate(cfg, args.run)
    out = output_dir(cfg, args.run)
    write_json(out / "self_retrieval.json", result)
    lines = ["| descriptor | top-1 | top-5 | n |", "|---|---:|---:|---:|"]
    for name, values in result["descriptors"].items():
        lines.append(f"| {name} | {values['top1']:.3f} | {values['top5']:.3f} | {values['n']} |")
    (out / "self_retrieval.md").write_text("\n".join(lines) + "\n")
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plot(result, figures / "descriptor_comparison.png")


if __name__ == "__main__":
    main()
