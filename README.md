# Trail Cam Mirror

**Final artifact** · [Open the project page locally](docs/index.html) · [Read the report](REPORT.md) · [Reproduce or deploy](REPRODUCE.md) · [Build notes](BUILD_NOTES.md)

Open `docs/index.html` in a browser to try the offline frame scrubber and watch the replay films. The standalone webcam demo lives in [space/](space/). The setup and timings below describe the original full build. Use [the replay environment](requirements-replay.txt) for the new sample.

Pose in front of a webcam; the app finds the real wildlife camera-trap photo whose animal has the most
similar **silhouette** and draws your outline over that animal, with its species, dataset, camera site and
timestamp. Nothing is trained except one small logistic-regression quality classifier.

CS180 final project. Results, counts and limitations are in [REPORT.md](REPORT.md).

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

All commands below are run from the repository root. Every threshold, path and model id is in
`config.yaml`. The scripts pick CUDA, Apple MPS or CPU automatically. Seeds are fixed (`seed` in the config).

Every stage caches its output under `data/runs/<run>/<dataset>/` and is resumable: re-running a stage
skips work that is already on disk. Use a new `--run` name for an experiment (`--limit 500` gives the
500-image development run).

## Pipeline: how to run each stage

Timings are from the full run on the hardware used here: Apple M5 laptop, 16 GB RAM, MPS, SAM 2.1
hiera-small. `<ds>` is `ena24` or `serengeti`.

| # | Command | What it does | Output | Time, ENA24 | Time, Serengeti |
|---|---|---|---|---|---|
| 1a | `src/01_download.py ena24 --run full` | Downloads ENA24 from Hugging Face, prints the schema, extracts images and per-image metadata | `data/ena24/images/`, `frames.parquet` | 4 s to extract and index 8,789 images (network download not timed separately) | |
| 1b | `src/01_download.py serengeti-meta --run full` | Streams the MegaDetector results and season metadata from LILA; no images yet | `data/serengeti/md_frames.parquet`, `frames.parquet`, `md_totals.json` | | 116 s (after a 3 GB metadata download) |
| 2 | `src/02_filter_boxes.py --dataset <ds> --run full` | Stage A box rules; logs the funnel | `stageA_selected.parquet`, `results/full/funnel_<ds>_stageA.json` | 1 s | part of 1b |
| 1c | `src/01_download.py serengeti-images --run full` | Downloads only the 30,000 selected Serengeti frames, resized to 1280 px | `data/serengeti/images/` | | 1,956 s (33 min), 0 failures |
| 3 | `src/03_segment.py --dataset <ds> --run full` | SAM 2 mask for each box | `masks/*.png`, `masks.parquet` | 868 s for 2,395 frames | 9,875 s (2 h 45 min) for 30,000 frames |
| 4 | `src/04_quality.py --dataset <ds> --run full` | Rule features, DINOv2 crop features, quality classifier, keep/reject decision | `quality.parquet`, `features/`, `results/full/quality_classifier.json` | 124 s first run, 6 s when features are cached | about 18 min first run, in two parts (776 s + 308 s) |
| 5 | `src/05_normalize_describe.py --dataset <ds> --run full` | 128×128 normalized outlines, mirrored copies, three descriptors | `outlines/{masks,hu,dino}[_mirror].npy`, `outlines/meta.parquet`, `results/full/outline_grid_<ds>.png` | 32 s | 399 s |

Prefix each command with `.venv/bin/python` and add `--config config.yaml` if you use a different config.
For Serengeti the order is 1b, 2, 1c, 3, 4, 5.

Stage 4 trains one classifier on the labels of all datasets in the run, so after adding labels re-run
stage 4 and then stage 5 for every dataset. Stage 5 rebuilds automatically when `quality.parquet` changed.

### Labelling tool

```bash
.venv/bin/python label_tool.py --mode quality --run full [--dataset serengeti]   # clean / bad per mask
.venv/bin/python label_tool.py --mode audit   --run full                         # 200-outline audit
```

Writes `labels/quality_labels.csv` (used by stage 4) and `labels/outline_audit.csv` (used by
`eval/outline_quality.py`). Labels are saved after every click and the tool resumes where you stopped.

## Live app

```bash
.venv/bin/python app.py --run full        # http://127.0.0.1:7860
```

The app has two tabs:

- **Live** (default): the webcam streams and the mask, top three matches and captions update about every
  0.3 s or as fast as inference allows. The previous match can stay first while it remains in the top three
  and trails by less than `app.live.min_score_gain`. Save and Record let you explicitly capture results.
- **Snapshot**: take a webcam photo or upload one, then click Match. The image stays in memory for the
  session, so you can re-match with another descriptor. This tab has "Random match" for comparison, the
  consent checkbox and "Flag top match as bad".

Both tabs show your person mask and the top three matches with your outline drawn on each animal's box,
plus species, dataset, location and timestamp, and let you choose the descriptor (IoU / Hu / DINO) and the
person segmentation method.

## Evaluation and figures

Each script takes `--run full` and writes to `results/full/`; figures are copied to `figures/`.

| Command | Output |
|---|---|
| `eval/funnel.py` | `funnel.csv`, `figures/filter_funnel.png` |
| `eval/outline_quality.py` | `outline_quality.json`: clean share of the 200 audited outlines, Wilson 95% interval |
| `eval/self_retrieval.py` | `self_retrieval.{json,md}`, `figures/descriptor_comparison.png` |
| `eval/user_study_app.py` (port 7862) | Gradio page; answers go to `results/user_study_answers.csv` |
| `eval/user_study_stats.py` | `user_study.json`: preference rate per descriptor, Clopper-Pearson 95% interval |
| `eval/failure_gallery.py` | `failure_gallery/*.png`, `figures/failure_gallery.png` |
| `eval/make_figures.py` | `figures/data_quality_grid.png`, `pipeline_strip.png`, `match_grid.png` (default descriptor), `match_grid_<other>.png` |

`eval/make_figures.py` and `eval/funnel.py` write into `results/<run>/figures/`; copy them with
`cp results/full/figures/*.png figures/`.

Tests: `.venv/bin/python -m pytest -q`.

## Repository layout

```
config.yaml            every threshold, path and model id
src/01..05_*.py        pipeline stages; src/tcm/ is the shared library
app.py                 live Gradio app
label_tool.py          labelling and audit tool
eval/                  evaluation and figure scripts
figures/               report figures (PNG)
results/               funnels, metrics, logs
labels/                human labels (quality labels, outline audit)
test_poses/            12 licensed human pose photos used for figures and the study (see CREDITS.md there)
data/                  datasets, masks, outlines, models (git-ignored, about 19 GB)
```

## Privacy

When you run the app locally, webcam and uploaded images are processed on this machine.
Live-tab Save and Record write selected results to `saved/`. A hosted Gradio instance processes images
on its server. In the Snapshot tab Gradio writes the photo to a temporary file; the app reads it into
memory, runs the match and deletes the temporary file immediately. The image is kept only if you tick "I
agree to save this image for the user study", in which case it is moved to `data/study_poses/`
(git-ignored). Gradio's own cache is also cleared hourly.

## Data credits

Both datasets are hosted by [LILA BC](https://lila.science) under the Community Data License Agreement
(permissive variant).

- **ENA24-detection** — Yousif H, Kays R, He Z. Dynamic Programming Selection of Object Proposals for
  Sequence-Level Animal Species Classification in the Wild. IEEE Transactions on Circuits and Systems for
  Video Technology, 2019. Loaded from the Hugging Face mirror `davanstrien/ena24-detection`.
- **Snapshot Serengeti** — Swanson AB, Kosmala M, Lintott CJ, Simpson RJ, Smith A, Packer C (2015) Snapshot
  Serengeti, high-frequency annotated camera trap images of 40 mammalian species in an African savanna.
  Scientific Data 2: 150026. https://doi.org/10.1038/sdata.2015.26
- **MegaDetector** results for Snapshot Serengeti (v1000-redwood) are the ones published on LILA.
- **Models**: SAM 2.1 (Meta), DINOv2 (Meta), MediaPipe selfie segmenter (Google), torchvision Faster R-CNN.
- **Test poses**: 12 Wikimedia Commons photos; authors and licences are in `test_poses/CREDITS.md`.
