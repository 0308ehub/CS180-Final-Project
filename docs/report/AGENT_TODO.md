# Handoff: finish the 4-page report on the full dataset

These are instructions for an agent finishing the CS180 final report for Trail Cam Mirror. Read the whole file before running anything.

Due: Monday Dec 15, 11:59 PM PT. The PDF goes to Gradescope and the site link to the gallery form. 180 has no page limit; 280A allows 4 pages plus an appendix. We keep it to 4.

## Where things stand

- `docs/report/index.html` is the report. It is a single page that prints to exactly 4 letter pages. `docs/report/report.pdf` is that print.
- `docs/report/fig/` holds every figure the page uses. `1i-scores.jpg` is no longer used.
- The story, structure and wording are agreed. Your job is to **swap in full-dataset numbers and better examples**, not to rewrite.
- Most replay numbers come from a small **replay sample** (899 outlines from ENA24 + Serengeti, built by `rebuild_replay.sh`). The pose results come from a 1,510-outline library. The full build is 22,048 outlines, but this laptop only has ENA24 (`data/runs/full/ena24/`). Serengeti has to be rebuilt.

## Ground rules (from the team, keep them)

- Tone: a plain blog-style walkthrough. Straightforward, with no weird bolding, no hype and no downplaying.
- Every example in the text must be something the reader can see: a figure or a table row. Don't add statistics pulled from logs that aren't shown, such as "the rabbit won 80 frames"; we removed those on purpose.
- No fluff charts. A figure earns its place only if it is a clear, real example of the step it sits beside.
- Timeline, in this order:
  1. face and upper-body posing
  2. hand shadow puppets, which a participant tried during a user test (a tangent)
  3. puppets with a guide box, where SAM found the wall in the class demo
  4. hand landmarks as SAM clicks
  5. full-body yoga poses, which work best
- The prior-work reference is Google Move Mirror. Shadow Art is mentioned only as the reason we moved away from hands.
- Leave these out. They were cut on purpose:
  - the burst-frames tangent (now one line under "too close to each other")
  - the finger-gap tiebreak experiment
  - novelty claims
  - the "one player, one room" caveat
  - the near-duplicates table row
- Don't publish `docs/presentation_demo/handpicked_photos/`. Those web photos have no recorded credit. The class-demo composite `fig/3b-classdemo.jpg` contains them, so flag it to the team before any public hosting.
- Don't deploy or push to Hugging Face. Deployment is decided with the team at the end.

## Tasks

### 1. Rebuild the full library (GPU)

Rebuild Serengeti with the stage scripts in `src/` (`01_download.py` … `05_normalize_describe.py`), using `config.yaml` as-is (`n_sample: 30000`). `rebuild_replay.sh` shows the exact order and flags for a small run; use the same steps with `--run full`, and keep the existing classifier: `--classifier results/full/quality_classifier.joblib`. SAM took about 3 h the first time.

Check at the end that the counts are close to the report's:
- 35,951 candidates
- 30,000 downloaded
- about 22K final outlines in total

If they differ, update the numbers in section 1 of the report and regenerate `fig/1c-funnel.jpg` (`eval/funnel.py`). Only add that figure back if there is room.

### 2. Rerun the measurements on the full library

Use the same control clips, so the comparison stays fair:
- `control/hands.mp4`: the hand clip, 150 frames at 10 fps; held frames are in `docs/replay/holds.json`
- `control/poses*.mp4` with their `*_cues.txt`: the whole-body clips

Scripts are in `eval/`:
- `replay.py`: per-frame matches
- `damper.py`: switches vs. damper gain
- `hands.py`: segmentation methods
- `walk.py`: the morph tour

Then update these in `index.html`:
- **Section 3 table and the paragraph above it:** switches during holds and average IoU for
  - all filtered outlines
  - four hand-picked
  - 50 representatives (k-medoids)
  - 50 + damper (0.02)

  Keep the sentence that walks through the numbers in order: 24 → 13 → 7.
- **"best and second-best within 0.02 IoU on 70 of 99 held frames"**, and the note that the replays use an 899-outline sample. If you now use the full library, change that note.
- **Clean hand masks, 0 → 136 of 150:** only changes if segmentation changes.
- **Section 4 pose table and the "1,510-outline library, 63% overlap" sentence.**

Check whether K=50 is still the right size on 22K outlines. If a different K is clearly better, use it and say so in one sentence. Don't add a sweep chart.

### 3. Pick better examples (needs a model that can look at images)

This is the part that needs a strong multimodal model. Look at the actual frames, and don't trust file names.

- **Hero (`fig/hero.jpg`) and pose figures (`fig/4a`–`4c`):**
  - Watch the full-library replays of the pose clips; `poses5_live_full.mp4` and its trim are the newest.
  - Pick the 2 best matches for the hero, and 2 good matches plus 1 honest failure for section 4.
  - A good match means a person would agree the animal is in the same pose, not just that the IoU is high.
  - Keep the layout: person frame | animal photo with the two silhouettes inset.
- **Flicker figure (`fig/3a-flicker.jpg`):** rebuild it from the new replay. It shows one held shape over five frames; the full-library row switches and the 50 + damper row holds. Match the caption to what it actually shows.
- **Morph strip (`fig/4d-morph.jpg`):** regenerate it on the new 50 representatives (`eval/walk.py`). Pick a start animal whose next steps look like a sensible blend.
- **Face (`fig/2a-face.jpg`):** this is currently the selfie-segmenter frames from the hand clip, standing in for face posing. If any real face or upper-body capture exists from the early version, use it instead and edit the caption.
- **Caption audit:** open every figure and check that its caption is literally true of that image.
  - Known trap: in `fig/1f-rules.jpg` the secretary birds are rejected by the *final* solidity rule. Don't say only the early rules rejected them.
- If a better real example exists for any section-1 figure (`1b`, `1d`, `1f`, `1h`), swap it in. Section 1 is the data cleaning the TA asked us to highlight.

### 4. Placeholders

- `[Team names]` in the subtitle: get them from the team; don't guess.
- `[demo link]` appears twice, in the subtitle and under What's next. Leave both until the team decides on deployment.

### 5. Print and verify

From `docs/report/`:

```bash
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf=report.pdf "file://$PWD/index.html"
```

The report must be exactly 4 pages. Render each page to an image and look at it:
- no figure split across pages
- no tiny unreadable figures
- no big empty gaps

If it spills to 5 pages, shrink figures first: the `--ar` aspect ratio on each `.shot` sets its height. Changing a figure's `--ar` controls how much space it takes. Only cut text as a last resort, and then cut repetition rather than facts.

### 6. Hand back

Commit on a branch, push, and open a PR. The PR should list:
- every number that changed, old → new
- every figure that was replaced
- anything you couldn't verify

Don't merge it yourself.
