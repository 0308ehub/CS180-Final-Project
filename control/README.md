# Control clips

Plain camera recordings, with nothing drawn on them, made with `./record_control.sh`. Feed the same clip through every detection method and every library so that each comparison changes one thing only.

| File | What | Use |
|---|---|---|
| `poses_control.mp4` | **The new main control.** Whole-body poses, 41.4 s, 10 fps, 640×360, raw. Cut from take 5 at 9.0–50.4 s, so the walk-in and the walk back to the laptop are removed. | Body-pose replay: person-mask methods × libraries |
| `poses5_live_full_trim.mp4` | The same clip matched against the 1,510-outline library (all 1,475 kept ENA24 outlines + the 35 Serengeti outlines in `space/`), SAM person mask, damper 0.02, 5 fps. Shows you, the matched camera-trap photo cropped to the animal, and both outlines. | Reference output and example for the write-up |
| `hands.mp4` | The original hand-shadow control, 15 s. | Hand replay (already in `docs/replay/`) |

## Poses in `poses_control.mp4` (times in the cut clip)

Approximate; the replay's automatic hold detection should find the exact windows.

| Time | Pose | Match in the 1,510 library |
|---|---|---|
| 0–5 s | Standing, facing the camera | Squirrel on a trunk or crow: **the honest failure** (a tall shape fits any narrow outline) |
| 6–10 s | Leaning forward on one leg, other leg back | Crow walking |
| 11–13 s | Forward fold, hands on the floor | Black bear walking |
| 13–16 s | Downward dog, side-on | Grazing white-tailed deer (works in every take) |
| 16–19 s | Hunched, arms hanging | Dog, nose down |
| 20–22 s | Sitting, leaning back | Bird with a long tail |
| 22–25 s | Leaning back, arms curved overhead | Fox squirrel with a curled tail |
| 27–32 s | Sitting, hugging the knees, facing the camera | **Bobcat sitting, facing the camera, 85%**, the best score of all takes: compact front-facing poses can match |
| 33–36 s | Hugging the knees, one arm up | Opossum with its tail up |
| 37–41 s | Crouched low | Dog sitting |

## Notes for the replay

- **Use `--person-method sam_box` (or `auto`, which falls back to SAM) for this clip.** MediaPipe's selfie mask leaves holes in the grey trousers against the pale wall, and its quality check sometimes accepts the broken mask. SAM with the person box was clean on every pose checked; the chair, table and shoes never end up in the mask.
- The trade-off from the hands clip shows up here too: on take 5, the 1,510-outline library gives a mean overlap of 63%, against about 49% for the 50-animal `space/` library on take 1, but it switches more often, and with only ENA24 available locally it lands almost entirely on backyard animals. A run that includes the full Serengeti outlines is the fair comparison.
- Side-on, low, horizontal poses with gaps between the limbs match best; tall front-facing poses fail. That is the "hard by construction" point: camera traps see whole animals, mostly side-on.
