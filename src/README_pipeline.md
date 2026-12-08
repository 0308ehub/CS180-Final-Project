# Trail Cam Mirror offline pipeline

Run from the repository root with the project interpreter:

```bash
.venv/bin/python src/01_download.py ena24 --run dev500 --limit 500 --config config.yaml
.venv/bin/python src/02_filter_boxes.py --dataset ena24 --run dev500 --limit 500 --config config.yaml
.venv/bin/python src/03_segment.py --dataset ena24 --run dev500 --limit 500 --config config.yaml
.venv/bin/python src/04_quality.py --dataset ena24 --run dev500 --limit 500 --config config.yaml
.venv/bin/python src/05_normalize_describe.py --dataset ena24 --run dev500 --limit 500 --config config.yaml
```

Serengeti metadata and image preparation use:

```bash
.venv/bin/python src/01_download.py serengeti-meta --run full --config config.yaml
.venv/bin/python src/02_filter_boxes.py --dataset serengeti --run full --config config.yaml
.venv/bin/python src/01_download.py serengeti-images --run full --config config.yaml
```

Use `--max-md-images N` with `serengeti-meta` for a bounded streaming test. Every stage is resumable; use a distinct `--run` name for every subset experiment.
