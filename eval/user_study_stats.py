from __future__ import annotations

from pathlib import Path

import pandas as pd

from _common import arguments, output_dir, write_json
from tcm.evaluation import clopper_pearson


def summarize(answers: pd.DataFrame) -> dict:
    wins = int((answers.choice == answers.ours_side).sum())
    low, high = clopper_pearson(wins, len(answers))
    return {
        "preferred_ours": wins,
        "total": len(answers),
        "preference_rate": wins / len(answers),
        "ci_95": [low, high],
        "participants": int(answers.participant_id.nunique()),
    }


def main() -> None:
    args, cfg = arguments("Summarize user study")
    path = Path(cfg["paths"]["results"]) / "user_study_answers.csv"
    result = {"status": "no answers yet", "target": cfg["evaluation"]["user_study_target"]}
    if path.exists():
        answers = pd.read_csv(path)
        if len(answers):
            result = {
                "status": "ok",
                "ci_method": "Clopper-Pearson exact 95%",
                "target": cfg["evaluation"]["user_study_target"],
                "per_descriptor": {
                    kind: summarize(group) for kind, group in answers.groupby("descriptor")
                },
            }
    write_json(output_dir(cfg, args.run) / "user_study.json", result)
    print(result)


if __name__ == "__main__":
    main()
