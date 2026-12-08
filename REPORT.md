# Trail Cam Mirror — final report

Every number below was produced by code in this repository on the `full` run (Apple M5 laptop, 16 GB RAM,
MPS). Source files for each number are named so they can be checked.

## Summary

- **Outline database:** 22,048 clean animal outlines — 20,583 from Snapshot Serengeti and 1,465 from ENA24.
  This is well above the 2,000-outline minimum.
- **Outline quality audit:** 178 of 200 randomly sampled final outlines were judged clean, **89.0%**
  (Wilson 95% interval 83.9–92.6%). The target was 90%; the point estimate misses it by one percentage
  point and the interval includes it.
- **Self-retrieval:** DINOv2 silhouette embedding is clearly best (79% top-1), then IoU (48%), then Hu
  moments (39%).
- **User study:** not yet run — see "Evaluation still open".
- **Default descriptor:** DINO, on the self-retrieval result, with a caveat explained below.

## What was built

1. **Data** (`src/01_download.py`). ENA24 from the Hugging Face mirror (8,789 images with boxes; the
   mirror has fewer images than the roughly 10,000 on LILA). Snapshot Serengeti from LILA: only the
   MegaDetector results and season metadata were downloaded in full; 30,000 frames were then selected and
   only those images were fetched.
2. **Stage A, box filtering** (`src/02_filter_boxes.py`). Exactly one animal box, MegaDetector confidence
   ≥ 0.8 (Serengeti), box height ≥ 25% of the frame, ≥ 5 px from every edge; infrared vs colour tagged.
3. **Stage B, segmentation** (`src/03_segment.py`). SAM 2.1 hiera-small prompted with the box. All 32,395
   selected frames were segmented with no failures; the original-SAM fallback was never needed.
4. **Stage C, quality filter** (`src/04_quality.py`). Six rules (largest component, fill of box, SAM
   score, solidity, flat bottom, straight edge) followed by a logistic regression on DINOv2 CLS features of
   the crop plus the rule features, trained on 509 human labels.
5. **Stage D/E, outlines and descriptors** (`src/05_normalize_describe.py`). 128×128 binary outlines with
   aspect ratio kept, a mirrored copy, and three descriptors: raw mask (IoU), log Hu moments, DINOv2-small
   embedding of the black-on-white silhouette (cosine).
6. **Live app** (`app.py`). Live webcam tab that re-matches about every 0.7 s, plus a snapshot/upload tab; person mask; brute-force NumPy search over both
   orientations; top three matches with the user's outline drawn on the animal's box and species, dataset,
   location and timestamp; random-match button; consent checkbox.
7. **Labelling tool, evaluation scripts, figures, tests** (`label_tool.py`, `eval/`, `tests/`, 10 tests
   passing).

## Counts at each stage

Source: `results/full/funnel.csv`, figure `figures/filter_funnel.png`.

| Stage | ENA24 | Snapshot Serengeti |
|---|---:|---:|
| Images in dataset | 8,789 | 7,131,425 |
| Has an animal detection ≥ 0.8 | n/a (ground-truth boxes) | 1,624,046 |
| Exactly one allowed box | 7,897 | 786,437 |
| Box height ≥ 25% of frame | 3,393 | 519,311 |
| ≥ 5 px from edges | 2,395 | 113,652 |
| One frame per sequence | n/a | 63,239 |
| ≤ 2,500 per species | n/a | 35,951 |
| Selected, downloaded, segmented | 2,395 | 30,000 |
| Largest component ≥ 90% | 2,336 | 29,429 |
| Fill of box 20–60% | 1,997 | 26,546 |
| SAM score ≥ 0.9 | 1,916 | 25,509 |
| Solidity ≥ 0.40 | 1,916 | 25,254 |
| Flat-bottom check | 1,827 | 24,910 |
| Straight-edge check | 1,785 | 24,319 |
| Quality classifier (p ≥ 0.5) | 1,465 | 20,583 |
| **Final outlines** | **1,465** | **20,583** |

The final database has 20 ENA24 species and 129 Serengeti label categories across 224 Serengeti camera
sites. 60% of ENA24 outlines and 4% of Serengeti outlines come from infrared frames.

## Evaluation

### Quality classifier (`results/full/quality_classifier.json`)

509 labels (300 ENA24, 209 Serengeti; 383 clean, 126 bad), 5-fold stratified cross-validation.

| | Value |
|---|---|
| Accuracy | 83.9% ± 2.4% |
| Majority-class baseline | 75.2% |
| Accuracy on ENA24 / Serengeti labels | 83.7% / 84.2% |
| "Bad" precision / recall | 68% / 66% |
| "Clean" precision / recall | 89% / 90% |

The classifier catches about two thirds of the bad masks that the rules let through.

### Outline quality audit (`results/full/outline_quality.json`)

200 outlines sampled at random from the final database (194 Serengeti, 6 ENA24), labelled by one person.

| Clean | Total | Share | 95% interval (Wilson) | Target |
|---:|---:|---:|---|---|
| 178 | 200 | 89.0% | 83.9–92.6% | ≥ 90% |

Target narrowly missed. A stricter classifier threshold does not fix it: among audited outlines the clean
share stays at 89% for every threshold from 0.5 to 0.9, so the remaining bad outlines are ones the
classifier is confident about. The 6 ENA24 outlines in the sample were 1 clean and 5 bad; that is far too
few to conclude anything, but it suggests ENA24 outlines deserve their own audit.

### Self-retrieval (`results/full/self_retrieval.md`, `figures/descriptor_comparison.png`)

200 database outlines, each perturbed (shift up to 8 px, scale 0.9–1.1, rotation ±10°, light morphological
noise), re-normalized and searched against all 22,048 outlines in both orientations.

| Descriptor | Top-1 | Top-5 |
|---|---:|---:|
| Raw mask, IoU | 48.0% | 62.0% |
| Log Hu moments | 38.5% | 49.5% |
| DINOv2 silhouette embedding | **79.0%** | **87.0%** |

For comparison, on the 89-outline development set the same test gave IoU 88%, Hu 67%, DINO 99% top-1. The
task gets much harder with 22,000 outlines, many of which are near-identical standing antelope.

### Evaluation still open

- **User study** (target: our match preferred over a random animal in ≥ 75% of answers). The study page
  is ready (`eval/user_study_app.py`): 24 questions, 12 poses × 2 descriptors (IoU and DINO), each
  showing our top match against a random database photo with the same outline overlay, in random
  left/right order. No answers have been collected, so there is no number to report.
  `results/full/user_study.json` currently says "no answers yet".

## Descriptor chosen and why

**DINO is the default**, because it is the only evaluation with numbers so far and it wins it by a wide
margin. The app reads the best descriptor from `results/full/self_retrieval.json`.

This choice is provisional. Self-retrieval measures robustness to small distortions of the *same* outline,
not how well a human pose is matched to an animal. On the 12 test poses the two leading descriptors behave
differently (`figures/match_grid.png`, `figures/match_grid_iou.png`,
`results/full/descriptor_top1_silhouettes.png`):

- **IoU** returns animals whose mass overlaps the pose: a lying lioness for cobra pose, a spread-winged
  secretary bird for warrior 3. Its top match overlaps the pose outline with IoU 0.43–0.70.
- **DINO** returns shapes with similar limb structure, often primates (a climbing monkey for chair pose),
  but with much lower overlap (IoU 0.20–0.48), and one Serengeti photo appears in the top three for three
  different poses.
- **Hu moments** are clearly worst: they are rotation invariant, so a horizontal plank matches a vertical
  giraffe neck.

The user study compares IoU and DINO directly and should decide the default.

## Known failure modes

See `figures/failure_gallery.png` (the 12 lowest-scoring top matches).

- **Bad outlines still in the database (about 11%).** Animals cut by the frame, partly hidden, or merged
  with a second animal.
- **Human poses that no animal makes.** Tree pose and triangle pose have no good animal counterpart; the
  match is a front-facing antelope or an animal with one raised limb.
- **Person segmentation.** MediaPipe's selfie segmenter fails on non-upright poses (it includes yoga mats
  and loses limbs). The app therefore cross-checks it against a person detector and falls back to SAM 2
  prompted with the detector box; the fallback was used for 6 of the 12 test poses. If no person is
  detected the app asks the user to step back.
- **Thin structures.** Horns, tails and thin legs dominate DINO similarity but barely affect IoU, so the
  two descriptors disagree most on leggy animals.
- **Corrupted source images.** A few Serengeti frames contain a rainbow-coloured rectangle. This is in the
  original files.
- **Species imbalance.** Five antelope species make up 39% of the database, so standing-quadruped matches
  are over-represented.

## What did not work, and deviations from the plan

- **Three starting thresholds were wrong for this data and were changed after labelling.** Fill of box
  went from 30–85% to 20–60%, and minimum solidity from 0.60 to 0.40. The labels showed that thin, leggy
  animals (low fill, low solidity) were mostly clean and that masks filling over 60% of the box were mostly
  blobs. These thresholds were tuned on the same labels used to train the classifier, so the
  cross-validated accuracy above is somewhat optimistic; the 200-outline audit is the independent check.
- **A sixth rule was added** (straight edge: the mask runs along a straight side of its box), because the
  first full run let through animals cut by tree trunks and frame borders.
- **Stage A was applied to Serengeti before downloading.** The rules were run on MegaDetector metadata for
  all 7.1 M images, and only the 30,000 selected frames were downloaded, with at most one frame per
  sequence and 2,500 per species. The funnel still counts the whole dataset.
- **Live video mode was added.** The original plan was single snapshots only; a live-updating tab was
  added on request after the first demo. It processes one frame at a time (0.2–0.5 s each) and never
  saves frames.
- **ENA24 has no location or timestamp metadata.** They exist only as text burned into the pixels, so the
  app shows "not available" for ENA24 matches.
- **ENA24 alone would not have been enough:** 1,465 outlines, below the 2,000 minimum. The project depends
  on Serengeti.
- **Hu moments are not a usable descriptor here** (see above).
- **Serengeti segmentation was slow:** 2 h 45 min for 30,000 frames on the laptop (about 3 images/s). No
  Colab GPU was used.
- **The first quality-classifier pass used ENA24 labels only**; Serengeti labels were added later and the
  classifier was retrained on both.
- **The first version of the user-study page was biased** (only our match had the outline overlay). It was
  fixed before any answers were collected.
- **The audit was done by a single labeller**, the same person who made the training labels.
- **Self-retrieval favours DINO but does not measure the real task**, as discussed above.
