#!/bin/bash
# Apple silicon, from the repository root with the Python environment active.
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=4
mkdir -p data/ena24/source
for file in ena24.zip ena24.json; do
    dest=data/ena24/source/${file/ena24.json/ena24_public.json}
    if [ ! -f "$dest" ]; then
        curl -fL --retry 3 "https://storage.googleapis.com/public-datasets-lila/ena24/$file" -o "$dest.tmp"
        mv "$dest.tmp" "$dest"
    fi
done
sed 's/n_sample: 30000/n_sample: 1000/;s/download_workers: 32/download_workers: 8/' config.yaml > data/replay.yaml
python src/prepare_lila.py
python src/02_filter_boxes.py --dataset ena24 --run replay --limit 1600
python src/prepare_lila.py --extract-index data/runs/replay/ena24/stageA_selected.parquet
python src/replay_sample.py
python src/02_filter_boxes.py --config data/replay.yaml --dataset serengeti --run replay
python src/01_download.py serengeti-images --config data/replay.yaml --run replay
for dataset in ena24 serengeti; do
    args=(--dataset "$dataset" --run replay)
    python src/03_segment.py "${args[@]}"
    python - "$dataset" <<'PY'
import sys, pandas as pd
root = f"data/runs/replay/{sys.argv[1]}"
selected, masks = [pd.read_parquet(f"{root}/{part}.parquet") for part in ("stageA_selected", "masks")]
if set(selected.frame_id) != set(masks.frame_id):
    raise SystemExit("Missing segmentations. Check the log and rerun to resume.")
PY
    python src/04_quality.py "${args[@]}" --classifier results/full/quality_classifier.joblib
    python src/05_normalize_describe.py "${args[@]}"
done
python build_custom_db.py docs/presentation_demo/handpicked_photos --run shadows
