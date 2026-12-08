from __future__ import annotations


def stage_a_rules(row, cfg: dict, dataset: str) -> dict[str, bool]:
    boxes = row["boxes"]
    excluded = {value.lower() for value in cfg["datasets"][dataset]["excluded_species"]}
    species = {value.lower() for value in str(row.get("species") or "").split("|")}
    allowed = not bool(species & excluded)
    if dataset == "serengeti":
        allowed = allowed and row.get("n_person", 0) == 0 and row.get("n_vehicle", 0) == 0
    single = len(boxes) == 1 and allowed
    if not single:
        return {"single_allowed_box": False, "minimum_box_height": False, "away_from_edges": False}
    x, y, width, height = map(float, boxes[0])
    minimum = height >= cfg["stage_a"]["min_box_height_frac"] * row["height"]
    margin = cfg["stage_a"]["edge_margin_px"]
    away = x >= margin and y >= margin
    away = away and x + width <= row["width"] - margin
    away = away and y + height <= row["height"] - margin
    return {"single_allowed_box": True, "minimum_box_height": minimum, "away_from_edges": away}
