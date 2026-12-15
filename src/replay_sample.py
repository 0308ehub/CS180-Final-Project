"""Stream only possible Stage A candidates into a separate sample index."""

import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import ijson
import pandas as pd
import yaml

ROOT = Path("data/serengeti")
CFG = yaml.safe_load(Path("config.yaml").read_text())
SOURCE = CFG["datasets"]["serengeti"]


def items(url, field):
    path = ROOT / "meta" / url.split("/")[-1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    with zipfile.ZipFile(path) as zf, zf.open(zf.namelist()[0]) as stream:
        # Some seasons contain non-JSON NaN values in annotation fields.
        # Finish the last line of each block so the token never straddles blocks.
        def blocks():
            while chunk := stream.read(1024 * 1024):
                yield (chunk + stream.readline()).replace(b": NaN", b": null")

        if field == "images" and url == SOURCE["md_url"]:
            yield from ijson.items(stream, "images.item", use_float=True)
        else:
            parser = ijson.items_coro(target := ijson.sendable_list(), field + ".item", use_float=True)
            for chunk in blocks():
                parser.send(chunk)
                yield from target
                target.clear()
            parser.close()


def candidates():
    threshold = CFG["stage_a"]["md_conf"]
    for record in items(SOURCE["md_url"], "images"):
        hits = [d for d in record.get("detections") or [] if d["conf"] >= threshold]
        animals = [d for d in hits if d["category"] == "1"]
        if len(animals) != 1:
            continue
        x, y, w, h = animals[0]["bbox"]
        if h < CFG["stage_a"]["min_box_height_frac"] or min(x, y, 1 - x - w, 1 - y - h) <= 0:
            continue
        yield dict(
            file=record["file"],
            norm_boxes=[[x, y, w, h]],
            n_person=sum(d["category"] == "2" for d in hits),
            n_vehicle=sum(d["category"] == "3" for d in hits),
        )


def join(md, season):
    url = SOURCE["season_url"].format(season=season)
    categories = {c["id"]: c["name"] for c in items(url, "categories")}
    rows = []
    for image in items(url, "images"):
        key = image["file_name"]
        rec = md.get(key) or md.get(key.replace("SER_S11/", ""))
        if not rec:
            continue
        w, h = image["width"], image["height"]
        x, y, bw, bh = rec["norm_boxes"][0]
        rows.append(
            dict(
                frame_id=image["id"],
                dataset="serengeti",
                image_path=str(ROOT / "images" / key),
                file=key,
                width=w,
                height=h,
                boxes=[[x * w, y * h, bw * w, bh * h]],
                box_species=["animal"],
                location=image.get("location"),
                datetime=image.get("datetime"),
                seq_id=image["seq_id"],
                n_person=rec["n_person"],
                n_vehicle=rec["n_vehicle"],
            )
        )
    labels = defaultdict(set)
    wanted = {r["seq_id"] for r in rows}
    for a in items(url, "annotations"):
        if a.get("seq_id") in wanted:
            labels[a["seq_id"]].add(categories[a["category_id"]])
    for row in rows:
        row["species"] = "|".join(sorted(labels[row["seq_id"]]))
    print(season, len(rows), flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = Path("data/runs/replay/serengeti")
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "candidates.parquet"
    if not cache.exists():
        pd.DataFrame(candidates()).to_parquet(cache)
    md = {r["file"]: r for r in pd.read_parquet(cache).to_dict("records")}
    paths = []
    for season in range(1, 12):
        path = out / f"season{season}.parquet"
        if not path.exists():
            join(md, season).to_parquet(path)
        paths.append(path)
    pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True).to_parquet(out / "frames.parquet")
