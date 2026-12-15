# Replaying Trail Cam Mirror

The finished article opens directly from [docs/index.html](docs/index.html). Its scope is the original 22,048-outline project plus a **separate replay sample**. The standalone browser search reads precomputed masks and measures both orientations of the selected library locally. The Space takes new photographs. Neither requires a checkout of the original 22,048 outlines.

## Publishable files

Use only `docs/index.html`, `docs/style.css`, `docs/lab/` and `docs/replay/` as the site root. This excludes the inherited planning notes and presentation folder, whose four web images have no recorded provenance. Their silhouettes are used in the article. Do not upload the whole checkout as the demo.

```bash
mkdir -p data/site
cp -R docs/index.html docs/style.css docs/lab docs/replay data/site/
python -m http.server 8000 --directory data/site
```

## Webcam demo and deployment

Run in Python 3.11. A new environment can be created with `uv venv --python 3.11 .venv`. The Space includes Gradio and the app database. Model weights are downloaded at first use. Start the local demo with the following commands.

```bash
cd space
uv pip install --python ../.venv/bin/python -r requirements.txt
../.venv/bin/python app.py
# After stopping the server
../.venv/bin/python benchmark.py
```

To deploy from the repository root, replace YOUR_USERNAME with the account that will own the Space. Run these commands only when ready to publish. The archive contains exactly the committed Space files. The upload will be public.

```bash
python -m pip install -U huggingface_hub
hf auth login
export SPACE_ID=YOUR_USERNAME/trail-cam-mirror
hf repos create "$SPACE_ID" --type space --sdk gradio --public
bundle=$(mktemp -d)
git archive HEAD:space | tar -x -C "$bundle"
hf upload "$SPACE_ID" "$bundle" . --repo-type space
printf 'https://huggingface.co/spaces/%s\n' "$SPACE_ID"
```

The deployment instructions follow the [Hugging Face CLI guide](https://huggingface.co/docs/huggingface_hub/en/guides/cli). The project brief forbids signing in or pushing from this task. No remote Space is assumed.

## Regenerate from data

Use an Apple silicon Mac with MPS, Python 3.11 and ffmpeg with libx264 and libvpx-vp9. Run from the repo root. The historical build uses a different environment and describes a different sample. `requirements-replay.txt` pins the versions used here.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-replay.txt
source .venv/bin/activate
export HF_HOME="$PWD/data/models/huggingface" OMP_NUM_THREADS=4
bash rebuild_replay.sh
python eval/replay.py
python eval/gallery.py
python eval/damper.py
python eval/export_space.py mirror50
python eval/lab.py
python eval/parts.py
python eval/walk.py
bash eval/web_video.sh
python eval/page.py
python -m pytest -q
```

The shell script fetches the public ENA24 archive and metadata if absent, filters to the images actually in the public archive, takes a seed-0 draw of 1,600 records and applies Stage A. It streams the Serengeti MegaDetector archive, eliminates impossible boxes before the season join, reads all eleven season files, then applies Stage A with one frame per sequence, at most 2,500 per species label and a seed-0 final draw of 1,000. It downloads only the selected Serengeti images. The original scripts perform SAM segmentation and descriptor extraction. The quality stage now accepts the team's existing fitted classifier through `--classifier`. Only use trusted joblib files. The original training path remains available without that flag.

`data/runs/replay` and `data/runs/shadows` are the two prerequisites for the one-command replay. The script checks for missing segmentations and can resume from checkpoints. Use a clean sample directory when changing seeds or data versions. Rebuilding the control overwrites the generated shadows run. Full builds still use the original README instructions. The all-pairs consolidation matrix is quadratic and intended for this replay sample.

`python eval/consolidate.py --run replay --threshold .82 --k 12 25 50 100` independently creates the distinct and medoid libraries. Each `data/runs/<name>/selection.json` stores source indices, groups, removals and parameters. The app reads the same local source images as the sample. The deployable Space is independent of those paths.

```bash
python app.py --run mirror50 --person-method center_box
# Or the original classroom control
python app.py --run shadows --person-method center_box
```

Choose IoU in the live tab. The replay processes every frame without app timing, uses the app's damper function only on row 6 and resets the previous ID after a missing query. The caches in `data/replays` key on the clip, source, device and model settings. Clear that generated cache when changing model weights. Inspect the regenerated CSVs before republishing. The written interpretations and visual mask review pertain to the checked-in run.

## Output map

- `REPORT.md` is the article source. `eval/page.py` renders it with `eval/page.html` and `docs/style.css`.
- `figures/replay/` holds full-size generated illustrations. `docs/replay/` contains publishable copies, filmstrips, seven row videos, the synchronized hand comparison, frame CSVs, metrics, hold ranges and the detection table. Rows 7–9 in the CSV are additional library sizes for the trade-off curve.
- `docs/lab/` holds the offline search, recorded-frame sprite, masks and selected animal crops. `space/animals.json` identifies each photo. Its order matches the browser search.
- `results/full/` contains original run counts, classifier evaluation, audit and self-retrieval results. `results/replay/` contains the new sample funnel. `labels/` contains both original label sets.
- The integration test expects an optional `data/runs/dev500/ena24` fixture. Use the 500-record ENA24 development build from the README to enable it on a fresh machine.
