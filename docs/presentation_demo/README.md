# Presentation demo (12/8): the hand-picked control

This is the demo shown in the in-class presentation. It is the **small-scale control** in the story: before trying to make the full 22k camera-trap database behave, we checked what the experience looks like with only a few, very distinct, hand-picked silhouettes.

## Motivation

The full database has many near-identical shapes. Live matching against it **flickers**: a tiny hand movement flips the top match to a totally different animal, because the scores of the top candidates are almost equal.

The camera-trap silhouettes also look nothing like hand-shadow puppets:
- Animals walking past are side-on whole bodies, often small, dark or infrared.
- A puppet is a deliberate, clean shape, usually just a head.

`handpicked_vs_ena24/` shows this directly. Each image is one clean hand-picked animal silhouette with its top 3 ENA24 matches for IoU, Hu and DINO. Even a perfect dog-head silhouette pulls back blobby bodies of raccoons, foxes and bears.

So we asked what happens if the database is only a handful of shapes that are each clearly different and clearly recognisable.

## What's here

| File | What it is |
|---|---|
| `presentation_demo.mp4` | The live recording from the presentation, 20 s at the app's ~2 fps match rate. Layout: camera with mask and green guide box \| the hand outline \| the matched photo with the outline drawn on it. |
| `handpicked_photos/` | The 4-photo database: bird, rabbit (`bunny3`), dog, giraffe. A swan was tried and removed. |
| `handpicked_vs_ena24/` | Each hand-picked silhouette matched against ENA24 (top 3 for IoU, Hu, DINO). The motivation for hand-picking. |
| `saved_match_dog/` | One "Save" from the live app: the dog puppet, its outline and the matched dog photo (IoU score 0.773). |
| `wall_capture_frame.jpg` | A failure frame from the start of the recording: the mask picked up the orange wall strip instead of the hand, and that strip matched the dog. This is the "wall capture" bug that later hand-mask fixes address (see `docs/MASTER_PROMPT.md`, step 8). |

## How it was made

```bash
.venv/bin/python build_custom_db.py shadows --run shadows       # photos in shadows/ -> SAM masks -> outlines
.venv/bin/python app.py --run shadows --person-method center_box
```

`build_custom_db.py` runs the same pipeline as ENA24 (detector box → SAM 2.1 → normalised outline → IoU/Hu/DINO descriptors). It skips the quality filter because the photos are hand-picked. `shadows/` itself is git-ignored; the copies in `handpicked_photos/` are downsized to 800 px.

## What it showed

- **It works as an experience.** With four very different shapes, each puppet lands on a recognisable animal: wings → bird, two fingers → rabbit, flat hand with a jaw → dog. The match stays put while you hold a pose.
- **It doesn't scale as-is.** Four photos is a toy. The fit is loose, since every pose has to land on one of four shapes. And the photos are web images, not camera-trap data.

That leads to the next step in the story: build a database of distinct silhouettes automatically from the full camera-trap set.

## Note on the photos

The four animal photos are web images used for the in-class demo, and their sources weren't recorded. Before this page is shared widely, credit them or replace them with camera-trap outlines.
