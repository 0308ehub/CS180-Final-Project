# Master prompt: Trail Cam Mirror final write-up

You are finishing a CS180 (UC Berkeley, computer vision) final project for a team of four. The final report is due soon and time is short. Favour fewer things done very well over many things done partly.

The specifics below (ladder rows, metrics, file names, K values, figure lists) are our current best guess, not requirements. You're trusted to work out details we didn't specify and to improve on the ones we did. What must hold:
- The story in section 2.
- Its standard: lots of real examples, and honest numbers.

The full course spec is at the end (Appendix). Read it, because it defines what "good" means here. The spec asks for the creative process, including where we pivoted and why, so the write-up walks through every step we took, not just the final system.

## 1. What the project is

**Trail Cam Mirror** answers your pose with a real wild animal from camera-trap photos whose silhouette matches. It started with body poses (yoga, `test_poses/`). It pivoted to hand shadow puppets, which are more fun and more distinct.

Be upfront that the idea is hard by construction. Camera traps catch animals walking or grazing past, mostly side-on whole bodies and never posed. Hand shadows are deliberate, distinct shapes, often just a head. Raw natural data will never match puppets perfectly. The contribution is the sequence of measured improvements that makes it work as well as it does. Say this early and come back to it in Limitations.

Read the repo before starting:
- `REPORT.md`: the current write-up, all existing numbers, the build steps, known failure modes, and "What did not work". Read it first; much of the story below is already documented there.
- `src/01_download.py` … `src/05_normalize_describe.py`: the dataset build, stage by stage.
- `src/tcm/`: matcher, descriptors (IoU / Hu / DINOv2), quality classifier, and person and hand masks (`person.py`).
- `app.py`: the Gradio app.
  - `--run <name>` picks the database.
  - `--person-method {auto,mediapipe,sam_box,center_box}` picks the hand mask; `center_box` is the current, fixed version.
  - Live mode has a flicker damper (`stabilize_matches` / `min_score_gain`).
  - The app's own Record button saves composited frames at about 2 fps with overlays drawn on, so don't use them as pipeline input. `saved/rec_*/recording.mp4` is a real example of what the live app looked like, so you can use it as a demo of the app itself.
- `label_tool.py` and `labels/`: how the quality labels and audit were made.
- `eval/`, `figures/`, `results/`, `saved/`, `tries/`: existing evaluation, figures, saved demo triptychs, and earlier shadow-puppet tries.
- `build_custom_db.py`: builds a small database from photos.
  - `data/runs/shadows/` is the hand-picked tiny database built from `shadows/`.
- `config.yaml`: every threshold. The hand-mask settings are under `person:` (see section 3).

Data: use the full database, Snapshot Serengeti plus ENA24 (22,048 outlines). Serengeti is the main one.
- `data/` and `shadows/` are git-ignored, so a fresh clone has neither. Check what's actually on your machine first.
  - On the original laptop, only ENA24 exists, under `data/runs/full/ena24/`. The app logs "skipping missing outline dataset: serengeti" there.
  - On a fresh clone, rebuild with the pipeline scripts. For the hand-picked tiny database, copies of the 4 photos are in `docs/presentation_demo/handpicked_photos/`. Rebuild it with `build_custom_db.py docs/presentation_demo/handpicked_photos --run shadows`.
- Work out how to get Serengeti back. Its source and the build steps are in the repo and `REPORT.md`, and the original build took roughly 3 h of SAM.
- For the "no curation" baseline you need the rejected masks as well as the kept ones. ENA24 still has all of them: `masks/` holds all 2,395, and `quality.parquet` records why each was rejected.
- Choose the fastest sound route, for example rebuilding only what the story needs, or a representative subset. Say what you did in the write-up.

TA feedback:
- "Choose one: scalable for huge datasets or compelling outputs from a cleaned dataset". We chose **compelling outputs from a cleaned dataset**.
- "Just make it more precise".
- "Have a secondary feature like continuously morphing through the different animals, also really highlight creating the dataset".
- Have **lots of examples** in the final artifact.
- A deployed version people can run and interact with would make it much stronger.

## 2. The story: every step we took

Tell it as a narrative: what we started with, what worked, what didn't, and what we did next. Each step gets:
- **A picture of the step**: a grid of real examples, including failures.
- **A number**, if one exists or is cheap to measure.
- **A clip or filmstrip** from the control-clip replay, where the step affects what the user sees (section 3).

Most of the data steps are documented in `REPORT.md`, so reuse its numbers and turn them into visuals.

1. **The idea and the pivot.**
   - Your pose, answered by a real wild animal.
   - We started with yoga poses, then moved to hand shadow puppets. Explain why.
   - Prior work and what's new (section 4).
2. **Getting the data.**
   - ENA24 and Snapshot Serengeti: what they are, how much there is, and what's in them.
   - Selection was done on metadata before downloading (7.1M Serengeti images → 30,000 fetched), keeping one frame per sequence and at most 2,500 per species.
   - The funnel figure with example images at each stage.
3. **Box filtering (stage A).**
   - The rules: exactly one animal, confident detection, big enough, not touching the edges.
   - Kept vs. dropped examples.
4. **Segmentation (stage B).** SAM 2.1 box-prompted, with typical good and bad masks.
5. **Choosing good silhouettes (stage C).** This is the core dataset contribution; give it room.
   - The six rules.
   - The thresholds we got wrong, and how labelling showed it (fill and solidity changed; the straight-edge rule was added after the first full run).
   - The labelling tool, the 509 labels, and the logistic-regression classifier (83.9% cross-validated).
   - The 200-outline audit (89% clean, single labeller; be honest about that).
   - Grids: kept vs. rejected outlines by reject reason, and the classifier's most and least confident calls.
6. **Outlines and descriptors (stage D/E).**
   - Normalised outlines.
   - IoU vs. Hu vs. DINO: Hu failed; self-retrieval favours DINO but doesn't measure the real task.
   - Why IoU is used for live matching.
7. **The live app.** Snapshot first, then a live mode added after the first demo. Show it working using `saved/rec_*`.
8. **Detecting the hand: from baseline to fixed.** Each attempt, on the same control-clip frames:
   1. MediaPipe selfie segmentation (baseline): masks the person, not the hand; often inverted or capturing the wall.
   2. SAM with a box.
   3. Fill and edge rejection: a mask that fills the box or runs along its border is background.
   4. Hand-landmark points as SAM clicks.
   5. The fixed center guide box.
   - Report how often each version produces a clean hand mask on the clip. Show inverted, wall and clipped failures next to the fixed result.
9. **What didn't work: flicker.**
   - With 22k outlines, many near-identical shapes score almost the same, so a tiny hand movement flips the match to a completely different animal.
   - One line on why: the score gap between #1 and #2 is tiny.
10. **The fix at small scale.** A hand-picked database of a few very distinct shapes (`shadows/`). This was our first shadow demo and the one shown in the presentation: stable and recognisable, but puppets fit it only loosely.
    - Everything from that demo is in `docs/presentation_demo/` (see its README):
      - the recording
      - the 4 photos
      - each photo's silhouette matched against ENA24, which is why we hand-picked
      - a saved match
      - a wall-capture failure frame
    - Use it as the control demonstration for this step.
11. **Consolidation: scaling the fix to the full database.** Turn the hand-picking into an algorithm:
    1. Drop bad outlines (quality model).
    2. Group near-duplicates (pairwise IoU above a threshold, taking the max over mirrored copies).
    3. Keep the cleanest outline per group.
    4. Optionally reduce to K shapes with k-medoids on 1 − IoU.
    - Show how many outlines each step removes, a near-duplicate cluster with its kept outline, and the stability vs. fit trade-off. Pick a sweet spot.
12. **Limitations and future work.**
    - Most hand shapes look like blobs, so whole-shape comparison misses what makes an animal recognisable: ears, horns, snout, and their angle relative to the body.
    - Camera traps show bodies; puppets are often heads.
    - Show 3–4 such failures and describe a part-based approach as future work.
    - Only attempt it if everything else is finished. Keep it cheap, for example a protrusion count or angles from convex-hull defects used as a tiebreak, and report honestly whether it helped.

Optional secondary feature, only if steps 1–11 are done:
- A smooth morph between matches using signed-distance-field interpolation of the two silhouettes, then a cross-fade to the photo.
- And/or an offline "walk" video that morphs through the consolidated database in shape-similarity order.
- This answers the TA's morphing suggestion.

## 3. The control clip: one recording, every version

### What it is

**`control/hands.mp4`** (already recorded):
- 15 s, 150 frames, 10 fps, 640×360, plain webcam with no overlays, **not mirrored**.
- Recorded with `record_control.sh`. The recorder's preview showed the guide box and was mirrored; the saved file has neither.
- Contents, roughly:
  - 0–2 s: entering frame.
  - 2–4 s: a "hang loose" hand.
  - 4–7 s: two fingers up (rabbit ears).
  - 7–10 s: the same shape tilted sideways and pointing.
  - 10–15 s: a spread, claw-like hand.
  - Check this yourself.
- Known quirks, all useful as hard cases for the hand-mask comparison:
  - The forearm always enters the box from below.
  - The head overlaps the right edge of the guide box in several frames.
  - The hand reaches the top edge of the box early on.
  - There's a bright light strip on the right wall.

Any other video in `control/` is an additional clip; use the newest one as the main clip if more are added.

### The built-in hand-detection settings

They're in `config.yaml` under `person:`; use them as they are unless you find a better setting and say so.
- **Guide box (`center_box`):**
  - Centered in the frame, `width_frac: 0.5` and `height_frac: 0.6`. On the 640×360 clip that is x 160–480, y 72–288.
  - `max_fill_frac: 0.9`: a mask filling more of the box than this is treated as empty.
  - `max_edge_frac: 0.35`: a mask covering more of the box border than this is background.
- **Hand landmarks (`hands`):**
  - MediaPipe hand landmarker, `min_confidence: 0.3`.
  - Landmarks are used as SAM click prompts. The box around the hand is padded by `box_pad_frac: 0.15`.
- **Baseline (`mediapipe`):** the selfie segmenter, `threshold: 0.5`, with area and largest-component checks (`area_frac_min/max`, `largest_cc_frac_min`).
- **`sam_box`:** person detector box (`detector_score_min: 0.70`) → SAM.
- **App:** live frames are resized to `max_side: 640`, and the damper uses `min_score_gain: 0.02`.
- **Models:** downloaded to `data/models/` on first use (URLs in the config).

### How to use it

Build `eval/replay.py`. It feeds every frame of a clip through the real pipeline (hand mask → normalize → match), offline and deterministically. It doesn't use the app's live re-match interval or the damper unless a row turns them on.
- **Hold windows:** detect them automatically, for example spans of at least 1 s where consecutive hand masks overlap strongly.
  - Save the detected windows to a file.
  - Show them in the output, so a human can check them.

Run it for each row of this ladder. Each row changes one thing from the row above.

| # | Hand mask | Database | Damper |
|---|---|---|---|
| 0 | naive (`mediapipe`) | Raw SAM output, no rules or classifier | off |
| 1 | naive | Quality-filtered (current full DB) | off |
| 2 | fixed (`center_box`) | Quality-filtered | off |
| 3 | fixed | Hand-picked tiny DB (`shadows`) | off |
| 4 | fixed | Deduplicated | off |
| 5 | fixed | Consolidated, K ≈ 50 (or whatever K the trade-off says) | off |
| 6 | fixed | Best of 4/5 | on |

Separately, run the hand-detection ladder: all the mask methods from step 8 on the same frames, with the database fixed. This one isolates detection.

Use IoU matching throughout so rows are comparable. If DINO is cheap to add for the raw database, report it too.

**Ways to show the same clip.** Pick what explains each step best.
- **Mask view:** raw frame with the hand mask overlaid, one column per mask method. Shows the hand-detection progression.
- **Pipeline view:** raw frame → guide box crop → mask → normalised outline → top match. One frame per row, to explain the pipeline in one picture.
- **Demo view:** camera | outline | top match, as a video per row.
- **Ladder view:** all rows side by side in one synced video, so the viewer sees junk matches and flicker disappear.
- **Match timeline:** one colored bar per row, with each frame colored by which animal won. Flicker shows up as confetti and stability as long blocks. This is the clearest single flicker figure.
- **Score-gap plot:** the #1 vs. #2 score gap over time per database, showing why flicker happens.
- **Top-3 strip:** for a few held frames, the top 3 matches per database. Shows near-duplicates in the full DB vs. variety after consolidation.
- **Filmstrips:** about 8 frames, for the written report.

**Metrics per row:**
- Switches inside hold windows (lower is better).
- Mean top-1 IoU during holds (higher is better).
- Fraction of frames with a usable hand mask (for the detection ladder).
- For rows 0–1, how often the match is a junk outline. If it can't be judged automatically, give examples.

**Combined:**
- One metrics table.
- One trade-off plot: switches vs. top-1 IoU, one point per database.

In the write-up, call the clip a demo with numbers, not a benchmark, and say what's in it and who recorded it. To record more clips, use `./record_control.sh [seconds] [name]`. Stop the app's webcam first.

## 4. Other deliverables

- **Consolidated-database builder.**
  - Writes a new run folder that `app.py --run` can load directly.
  - Records the threshold and K used, and how many outlines each step removed.
- **Example grids** for every story step, saved to `figures/`. Aim for many examples; the TA asked for this explicitly.
- **The final artifact.** Pick the format you think works best for this course (see Appendix: a blog post, app, report or video). A self-contained static project page in `docs/` is the default, since it can go on GitHub Pages.
  - Follow the story order.
  - Embed the replay videos, grids, table, timeline and plot, and link the deployed app.
  - Keep it readable by a non-technical person at the top level, with technical detail for an engineer underneath.
  - Include a short, accurate prior-work section. Verify every citation before using it. Candidates:
    - Shadow side: Shadow Monsters (Philip Worthington, 2004), Google Shadow Art (2019), HaSPeR (hand-shadow puppet recognition, ICCV 2025 workshop), Hand-Shadow Poser (SIGGRAPH 2025).
    - Data-driven graphics: ShadowDraw (2011), Photo Clip Art (2007), Hays & Efros Scene Completion (2007).
    - Our angle: as far as we found, nobody answers a hand shadow with a real photographed animal. Check this claim and soften it if needed.
  - Don't oversell.
- **Update `REPORT.md`** to the same story and numbers.

## 5. Deployment

Goal: a public link where a grader can try it themselves.

The default target is a Hugging Face Space (Gradio SDK, free CPU). Pick something else if it is clearly better.

Prepare a self-contained `space/` folder:
- A slim app. Webcam snapshot and upload are the main path; live mode only if it runs acceptably on CPU.
- Its own requirements file.
- The consolidated database only: a few MB of masks, crops and descriptors.
- 3–4 example frames from `control/hands.mp4` or `shadows/`, so it works without a webcam.
- A README with credits, and the dataset licenses (ENA24 and Snapshot Serengeti on LILA BC; check them).

Measure CPU-only latency locally. If SAM is too slow:
- Reduce resolution first.
- If that's not enough, fall back to the `mediapipe` hand mask in the Space and say so on the page.

**Do not create accounts, log in, or push anything.** Stop with the folder ready and list the exact commands the team should run to deploy it.

## 6. Priorities and cut order

Do them in this order. If time runs short, cut from the bottom:
1. Replay harness, ladder rows 0–5, the hand-detection ladder, and the match timeline and metrics table.
2. Consolidated-database builder.
3. Example grids for every story step.
4. The final artifact and `REPORT.md` in story order.
5. Deployable `space/` folder.
6. Row 6 (damper), extra clips, and the morph feature.
7. Part-based features experiment.

## 7. Constraints

- Keep it simple, and don't add heavy new dependencies. Reuse the existing outlines and descriptors where they're good enough.
- Don't break the live app. `python app.py --run shadows --person-method center_box` must keep working.
- Every number states how it was measured and on what: which clip, which database, how many frames.
- Show failures as well as successes.
- Don't commit large data, videos over about 20 MB, or third-party images we can't redistribute. Keep them in git-ignored folders and link them, or compress them.
- The machine is an Apple-silicon Mac with MPS for torch. Fall back to CPU where it is faster.
- All tests in `tests/` must still pass.

## 8. Flexibility

This plan is a starting point, not a script.
- If you find a simpler or more convincing way to show the same point (a better metric for flicker, a cleaner selection method, a clearer figure, a better artifact format), use it and explain why in one line.
- Existing code is not sacred. If a part of the repo (pipeline, app, eval scripts, report) would be clearer, faster or more correct rewritten, rewrite it. Keep the outputs the story depends on working, and say what you rewrote and why.
- If a step turns out much harder than expected, cut it, say so, and put it under Limitations rather than shipping something half-done.
- If something in the repo contradicts this prompt (a file moved, a number differs), trust the repo and tell us.
- Don't add features outside the story above. Making what's there excellent comes first.

## 9. Done when

- [ ] `eval/replay.py` runs end to end on `control/hands.mp4` with one command and writes:
  - per-row videos
  - the hand-detection comparison
  - the match timeline
  - the metrics table
  - the trade-off plot
- [ ] The consolidated database builds and loads in the app.
- [ ] Every story step in section 2 has an example grid, and a number or clip where one applies.
- [ ] The final artifact and `REPORT.md` follow the story and embed everything.
- [ ] The `space/` folder is ready to deploy, with its CPU latency measured, or a note saying why deployment was cut.
- [ ] All tests pass.

## 10. Report back

Finish with:
- What changed (files).
- The metrics table.
- What was cut or changed from this plan, and why.
- Where every figure and video is.
- The exact commands to deploy.

---

## Appendix: course spec (verbatim)

Now that we're partway through check-in 1, we wanted to give some extra guidance on project ideas and what we mean when we say "cool" projects. This is a new project format, and an experiment in what a post-LLM final project could look like. Coding agents have subsumed much of the technical implementation, so we see the final project as the chance to exercise and reconnect with your creativity. We know this is hard and takes time!

There is no one-size-fits-all template for a cool project. Just as with art, there is no single correct answer, but cool projects tend to share a few common attributes.

Position your work: Cool creative projects do or solve something that hasn't been done before. For example, take this painting made by Claude Fable (https://www.reddit.com/r/ClaudeAI/comments/1xvghd1/fable_52_painting_in_ms_paint/). We consider this project cool because it connects a very simple tool (MS Paint) with a frontier model in an unexpected way. Similarly, Gitbiome (https://gitbiome.com/) rethinks the way we visualize git repositories through a procedurally generated Minecraft world instead of a traditional dashboard. Every project should show what already exists, and what's unique about your project. Push and subvert the boundaries of what's been done!

Explain your creative process: Especially for more artistic projects, we want to know your creative process! How did your idea evolve over the semester? Where did you pivot, and why? Aim to weave a story in the limited presentation time by balancing both the journey and end product.

Iterating with AI agents: Work through multiple iterations with your favorite coding agent. This is not a few prompts, or even something that can be done in a single session. You should go through dozens, if not hundreds, of prompts. This new loop of human engineering is as effortful as programming of the past, but transformed into a higher-level intellectual loop of creative bounds-breaking, active learning (about technical background, artistic context, culture), critical thinking, decision-making, evaluation, and pivoting. This is practice in a new kind of collaboration, where you divide work and make decisions with your teammates while directing your own agents.

CS180/280A: Intro to Computer Vision and Comp. Photography

Fall 2026 - Final Project Instructions

Everyone is required to do a final project in groups of 4 which includes a project proposal, two midpoint check-ins, a project presentation, and a final artifact (e.g., report, app, webpage, video, or interactive installation). Take the proposal seriously! Your proposal will evolve over the course of check-ins, using the knowledge and results of each previous version to iterate. A strong project requires going through multiple iterations, and with AI, the iteration cycles are getting shorter. These projects go one of only two ways:

* You propose something very complex, with many intermediate steps, and it almost always fails. And even if it doesn't fail, the results aren't that exciting.
* You propose something utterly simple, but focus on a cool problem, cool idea, or cool results. These projects are likely to succeed.

So, remember, think technically simple, but cool or aesthetically pleasing.

AI Usage: In the first half of this course, you manually coded each of the projects. For the final project, we will be lifting this restriction and encourage AI usage for coding tasks. You will still be responsible for the technical details, and should be able to explain the core technical aspects of your project.

Iterations and Check-ins: In the past, implementation and testing an idea was often the most expensive and time consuming portion of a project. Because AI has reduced iteration time significantly, you will be required to do a 5-10 minute check-in with the GSIs at least 2 times. Your group will be expected to bring an updated proposal with substantive results to discuss at the check-in (see "Proposal Format").

Data Selection: Think very carefully about the available data for your problem. Beyond technical feasibility, do you have the amount of quality data required to have a successful project? Most projects succeed or fail based on the quality of data available!

Grading: This project is intended to build a portfolio of work that will help you in the real world, e.g. in getting a job. To this end, we will be gauging your projects on how "cool" / compelling they are. The check-ins are designed to help your project meet this bar. Here are some characteristics common in cool projects:

* Cool projects tend to have a very simple idea at the core, executed well.
* You can show the results and explain it to your nontechnical grandparent in a few minutes, and they will be truly compelled. You've made it so that it can be appreciated by a broad audience.
* You can show the results and explain it to an engineering hiring manager at a company, and they will understand it enough to be truly impressed with your contribution. This goes to your technical and/or creative prowess, and excellence in communicating what you did. The reaction to aim for is: "Wow, I want to learn more about this!".
* In explaining it, you can speak authoritatively and fluently about the relevant prior work. You actively teach how to understand what you started from and what your human contribution was. This goes to scholarship that has made you knowledgeable, and commitment to making others understand what you did and didn't do.
* In following up on your project, as staff will in grading your report and a hiring manager would before offering you a job, the details of your project are consistent with the story you've presented. That is, you championed what is excellent about your project, but you didn't oversell it. This goes to your credibility and reputation.

Staff grading of "coolness" will be an inherently subjective judgment, as it is in the real world. We will make a collective, subjective ranking of projects into buckets. There is no inherent reward for a time-consuming or complicated project if the final results are not compelling; on the other hand, as the old adage goes, creativity is 1% inspiration and 99% perspiration, so a highly successful project will surely involve a lot of human work -- iterative application of your creativity, experimentation, active learning, judgment, critical thinking, taste and resourcefulness.

The overall final project grade is broken down:

* Proposal: 5%
* Each check-in: 10% (Total 20%)
* Final Deliverable: 55%
* Presentation: 20%

Proposal Format: For each check-in, you will be required to update your existing proposal based on the results of initial experiments demonstrating the feasibility of your idea. Projects often go through multiple iterations, and it is perfectly acceptable and expected to have negative results especially during the early iterations. What's more important is using your findings to design the next iteration.

The proposal should be a short document pitching the idea. You should have about 1 page of text, and two pages of images or figures that are necessary to communicate the idea and data. The document should address the following questions (an augmented subset of DARPA's Heilmeier Catechism):

* What are you trying to do? Articulate your objectives using absolutely no jargon.
* How is it done today, and what are the limits of current practice? (If it's total new, motivate why it will be cool to do)
* What is new in your approach and why do you think it will be successful? (What is the specific novelty that you think you'll address and what's the insight you want to explore. Why do you have a hope of succeeding?)
* How long will it take? (Is this feasible? Are there resources you need?)
* How do you measure success? (How will you know if you have succeeded? Will you get advanced warning?)
* What have you tried so far (covering lessons from previous proposals), and what do the results say about your idea?
* What are your next steps? (Think of the minimal next experiment to run to give direction)
* What data will you work with, and where are you getting it from? Be sure to discuss the quality of data and what information is contained within it.

Your proposal should not address these questions one by one but instead tell a narrative.

You should meet with a GSI during office hours to get checked off for credit.

Final Report: The deliverables are different between 180 and 280A. For 180 projects, you will be expected to produce a high quality blog post, app, report, or video, explaining the problem, your methodology/data, and any unique insights you derived through the project.

280A projects will be required to write a 4 page, high quality workshop-style paper, and are highly encouraged to produce a corresponding project website with visualizations.

Final Presentation: Every team will do a two minute final presentation. These will be held at the usual lecture time and location during RRR week. Attendance is expected, and is a good chance to support and learn more about everyone's projects!

Important Dates:

* Final Project Mixer: 11/5
* 11/6 Form teams + initial ideas (Short 1 paragraph AI generated proposal)
* Initial Proposal: 11/13
* First Check-ins: 11/13 - 11/24
* Second Check-in: 11/30 - 12/4
* Presentation Dates: 12/8, 12/10
* Final Report: 12/15

FAQ:

We have a mix of graduate and undergraduate students, how will our project be evaluated?
Mixed projects will be held to the 280A standard.

Can we do more than 2 check-ins with the GSIs?
Yes! This is encouraged, but we only require 2 for credit.

Do all group members need to go to the check-in?
At least 2 group members need to be at the check-in.

Do we need to do something technically novel?
A cool project doesn't have to only be technically novel. A project that is technically simple, but incredibly creative or artistic also works.

Can we have a group of more or less than 4?
No, unless you really can't find another team member / another way and you make a private post on Ed and receive permission.

SOME IDEAS / DATA FOR INSPIRATION

(The spec's list of inspiration links and data sources — Street View, camera arrays, time-lapses, video+music, data sources, tools, diffusion papers, art/video projects, random ideas — is omitted here because none of it applies to this project.)
