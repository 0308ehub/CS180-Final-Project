# Trail Cam Mirror

A pair of fingers looks like rabbit ears to us. To a computer counting shared pixels, it can look more like a pair of legs. That difference became the most interesting part of building our mirror.

Camera traps catch whole animals grazing, walking and leaving the frame. A shadow puppet often describes just a head. We can never ask the animal to turn a little to the left. We can choose which photographs to keep, how to isolate the hand and when to let a new match take over.

**Our live choice was 50 photos.** Across five hold windows, the mirror switched pictures 24 times with 899 filtered photos. With 50 representatives and a short rule for near ties it switched seven times. The closer fit still belonged to the larger library.

## From yoga mats to rabbit ears

Our first mirror answered a full-body pose with a wildlife photograph. Try the second row below. In cobra pose the body stays low while the head rises. A resting lioness has the same rhythm. Then try tree pose. The search has very few tall, narrow shapes to work with.

![Twelve early yoga queries and their best matches in the original library. Each block reads left to right from pose to overlap, Hu moments and DINOv2. Scores use different scales.](docs/replay/poses.png)

Six of our twelve test poses needed a second segmentation method. The selfie model absorbed mats and lost limbs. Hands gave us another way to play. You can try a new animal while sitting at a desk, bend one finger and see immediately whether the mirror noticed. We traded the difficulty of fitting a body in the frame for the difficulty of separating a small hand from its owner.

**Where the idea fits.** [Google ZOO and bit.studio’s Shadow Art](https://experiments.withgoogle.com/shadow-art) uses AI to guide shadow play. [Raiyan, Amio and Ahmed’s HaSPeR](https://openaccess.thecvf.com/content/ICCV2025W/WCCA/papers/Raiyan_HaSPeR_An_Image_Repository_for_Hand_Shadow_Puppet_Recognition_ICCVW_2025_paper.pdf) studies recognition of puppet categories. [ShadowDraw](https://www.microsoft.com/en-us/research/publication/shadowdraw-real-time-user-guidance-for-freehand-drawing/) searches image edges to guide a drawing. We borrowed the idea of searching with a shape. Our answer is a particular animal at a particular moment, complete with whatever the trail camera happened to see.

## Seven million chances to walk by

Our two sources behave differently. Eastern North America’s ENA24 has annotated boxes around animals including birds, deer and raccoons. Snapshot Serengeti has long bursts of photographs, often of the same animal. A burst of nearly identical antelope gives the mirror many ways to change photographs without visibly improving the fit.

We chose to spend our time on the pictures people would see. For Serengeti we searched the detection files and season labels first. One frame per sequence and a cap of 2,500 per species label left 35,951 candidates. With a seeded draw we fetched 30,000 photographs from 7,131,425 metadata records.

![Original build, with a logarithmic count axis. The two sources narrow to 1,465 ENA24 and 20,583 Serengeti outlines.](docs/replay/filter_funnel.jpg)

| Original build | ENA24 | Serengeti |
|---|---:|---:|
| Indexed images | 8,789 | 7,131,425 |
| Single allowed box | 7,897 | 786,437 |
| Tall enough | 3,393 | 519,311 |
| Clear of edges | 2,395 | 113,652 |
| Selected and segmented | 2,395 | 30,000 |
| Passed six rules | 1,785 | 24,319 |
| Passed classifier | 1,465 | 20,583 |

**Two different runs.** The original build and audit describe 22,048 outlines. The database files were absent from this checkout. For the new replay we rebuilt a smaller library from both sources, including the rejected masks. We drew 1,600 ENA24 records before filtering and sampled 1,000 Serengeti frames after filtering, using seed 0 and the original fitted classifier. This lets us run every comparison on the same footage within the available compute time. The replay measures this sample alone.

The rebuild reached the same 113,652 edge-safe Serengeti frames, 63,239 unique sequences and 35,951 capped candidates as the original. Its final draw covered 200 camera sites across all eleven seasons. We segmented 456 ENA24 and 1,000 Serengeti frames, with no failures. Of these, 315 and 777 passed all six rules. The saved classifier retained 246 and 653 respectively. That left **899 outlines from 1,456 masks**.

## Leave room around the animal

We required exactly one allowed animal box, at least a quarter of the frame height, at least five pixels from each edge. Serengeti needed a MegaDetector confidence of 0.80 or higher. People and vehicles were excluded. An animal that extends past the edge has already lost part of its outline before we start.

![Original box selection. Four usable frames above four problems, including a tiny subject, multiple animals and clipping. A tree can still cut a silhouette inside a valid box.](docs/replay/data_quality_grid.jpg)

## What did the camera actually see?

We gave SAM 2.1 Hiera Small the box as a prompt and kept the candidate it scored highest. The original run produced 32,395 masks. Getting an answer every time sounded perfect until we looked at the answers.

![Replay sample. Read across from the detected animal through the padded crop, orange segmentation, mask and normalized outline. The last three rows fail the fill test. Normalization is shown for diagnosis even on rejects.](docs/replay/segmentation.jpg)

A camera can catch two animals overlapping. Grass can become part of a belly. The wrong mask can still have a neat boundary and a high model score. We needed a definition of a usable silhouette that we could inspect.

## Learning what to throw away

Our labelling tool put the photograph next to the cutout. A person could keep it, reject it or skip it. With the first labels we learned that a spindly set of legs was often exactly the detail we wanted.

![The labelling screen. The reviewer can check whether the mask preserves both horns and all visible legs.](docs/replay/label_tool_quality.jpg)

Our original fill range was 30–85% of the detection box. It penalized thin animals and admitted dense blobs. We shifted it to 20–60% and lowered minimum solidity from 0.60 to 0.40. After the first full run, animals sliced by posts and tree trunks led us to add a sixth rule.

| Keep a mask when… | What it catches |
|---|---|
| ≥90% belongs to one connected piece | Stray fragments |
| Mask area is 20–60% of box area | Almost empty or solid boxes |
| SAM score is ≥0.90 | Uncertain segmentation |
| Area is ≥40% of its convex hull | Sparse tangles |
| Bottom tenth covers <80% of width | A flat cut across the legs |
| Top or either side touches <50% along that edge | Straight cuts within a two-pixel band |

![Pairs from the rebuild, grouped by the first failed test. A rule can discard a perfectly recognizable animal too.](docs/replay/rules.jpg)

The first failed rule accounts for each rejection. In our 1,456-mask sample, 22 failed the component check, 173 failed fill, 103 failed the SAM score, eight failed solidity, 33 failed the flat-base rule and 25 failed the straight-edge rule. Of the 1,092 remaining masks, the classifier rejected 193.

**The seventh decision was learned.** We combined six measurements with DINOv2 features from the colour crop. Logistic regression learned from 509 labels, 300 ENA24 and 209 Serengeti. The first pass used only ENA24. Adding Serengeti gave the model examples from both environments. In five stratified folds accuracy was 83.9% ± 2.4 percentage points, compared with 75.2% for always predicting clean. It caught 66% of labelled bad masks. We kept scores of at least 0.5 after the rules.

![The four highest and four lowest clean scores among rule survivors in the replay sample. A score near one can still hide an incomplete animal.](docs/replay/confidence.jpg)

**Would a person keep the results?** The labels informed our thresholds, so cross-validation can flatter us. We checked a separate random sample of 200 original final outlines. One reviewer, also the training labeller, called 178 clean. That is **89%**, just below the 90% target, with a Wilson 95% interval of 83.9–92.6%. Only six audited examples came from ENA24. Raising the classifier cutoff to 0.9 left the observed clean fraction at 89%. A confident mistake survives a stricter cutoff.

## Three ways to see the same shape

We kept the largest connected piece, cropped with a two-pixel margin, centred it in a square and resized to 128 × 128. We tried each animal both ways round. A left-facing hand should have a chance to meet a right-facing fox.

![The rebuilt library. Six ENA24 crops above six Serengeti crops, each with its normalized outline.](docs/replay/outlines.jpg)

We distorted 200 original outlines with shifts up to eight pixels, scale factors from 0.9 to 1.1, rotations up to ten degrees and light erosion or dilation. Then we asked whether the original photo came back among all 22,048 candidates.

| Search method | First place | Top five |
|---|---:|---:|
| Intersection over union (IoU) | 48.0% | 62.0% |
| Seven log Hu moments | 38.5% | 49.5% |
| DINOv2 silhouette cosine | 79.0% | 87.0% |

Hu moments tolerate rotations so well that a horizontal plank found a vertical giraffe neck. DINOv2 was best at finding a perturbed copy of the same animal. That test says little about which animal feels right for a hand. The planned preference study collected no answers.

For our live comparison we chose **IoU**. Count the pixels shared by both silhouettes and divide by the pixels covered by either. We can show the disagreement directly, without another neural network pass. The original app also offers Hu and DINOv2, with DINOv2 the historical snapshot default.

## A mirror that moves

Our first version waited for a snapshot. After the first demo we added a live tab, a guide and a way to save a match. In the classroom version, the left panel shows what the webcam saw, the middle shows the shape we searched for, and the right shows the answer.

![From the presentation. On the left the wall wins. On the right a saved dog puppet produced 0.773 overlap against the hand-picked dog.](docs/replay/presentation.jpg)

The live app processes one image at a time, with a configured interval of 0.3 seconds. The presentation recorder saved 37 composite frames across about 20 seconds. Those frames already contain overlays. We needed fresh footage for a fair replay.

## Finding a hand in a room

A team member recorded one continuous, unmirrored webcam take, contributed by Stephane Finot. At 10 frames per second, the 15 seconds give us 150 chances per method. A hand enters, makes a shaka, lifts two fingers, points sideways and folds into a claw. The forearm enters from below, a face crosses the guide and a bright stripe runs up the wall. This is a demo with numbers. One room and one performer cannot tell us how it generalizes.

[Six methods on the same 150 frames. Orange marks the selected pixels.](docs/replay/hands.mp4)

The selfie segmenter did its job too well. It found the person. Prompting SAM with a person detector still asked for the wrong object. A centred box sometimes reversed the problem and gave us the wall with a hand-shaped hole in it.

We tried rejecting masks that filled over 90% of the guide or covered over 35% of its border. The breakthrough was to tell SAM which pixels we wanted. MediaPipe estimates a wrist and four knuckles. We passed those five points as positive clicks inside a padded hand box.

The final version accepts hands centred inside the middle 320 × 216 pixels of the 640 × 360 frame, clips to that guide, and keeps the largest component. Without landmarks it tries the edge-checked box candidates and, if necessary, their least-bordered candidate’s inverse. Clipping can remove a fingertip. The guide can still find something when no hand is present.

![Eight moments across six versions. Look at the bright wall, the missing fingertips and the sideways pointing gesture.](docs/replay/hands.jpg)

| Method | Any mask / 150 | Clean hand / 150 |
|---|---:|---:|
| Selfie | 150 | 0 |
| Person box + SAM | 150 | 0 |
| Guide alone | 150 | 0 |
| Guide with edge checks | 150 | 0 |
| Landmark clicks alone | 146 | 136 |
| Clicks in guide with fallback | 150 | 136 |

An AI visual review of the six mask strips covered all 150 frames. Our strict count requires the whole gesture inside the guide, recognizable fingers, no substantial forearm, and no face or wall. The first 12 frames are entry. In the click versions we also excluded frame 81 for a shortened finger and 85 for an attached forearm. A looser wrist criterion would give the guide more credit in the last part of the clip. These are visual judgements from one review, without pixel-level ground truth.

**The guide added no clean frames here.** From frame 12 onward the two click methods produced identical masks. In the first few frames the fallback found pieces of the room. We kept the guide because it tells the player where to put their hand. The evidence for better segmentation belongs to the clicks.

There is a trap in comparing the scores. The edge-checked box reached **0.706** mean top IoU during holds against the same 899 animals. The landmark method reached **0.651**. Even a wall can find a close match if the scoring function only sees its outline.

## Why the mirror flickers

The original 22,048 outlines include long runs of similar standing animals. A change of a few pixels can move one photo past another. We wanted to see how often the mirror changed its mind while the player tried to hold still.

For every version we replayed every frame without waiting between searches. We marked a hold when at least ten consecutive frames had neighbouring hand masks with IoU of at least 0.80 in camera coordinates. We chose 0.80 by inspecting the opening gestures, before comparing libraries. Every row uses the same five windows, including the selfie baseline. They span **99 frames and 94 adjacent pairs**. A switch means the winning photograph changed between two frames in the same window. Turning the same photograph around does not count.

![Five samples from each detected hold. Frames 21–33, 36–55, 61–79, 103–115 and 116–149. The last two are phases of the same spreading hand.](docs/replay/holds.jpg)

![A rabbit becomes a baboon for one tenth of a second, then switches back. The same five queries are shown above the 899-photo library and the damped 50-photo library.](docs/replay/flicker.jpg)

![The same recording searched seven ways. A change of colour marks a new photo. The lower plot tracks the margin between first and second place for two libraries.](docs/replay/timeline.png)

With the final hand masks and 899 photos, first and second place were less than 0.02 apart on **70 of the 99 held frames**. The median lead was 0.013. A small tremor can replace an entire photograph. The score gap explains why these changes are possible. It cannot tell us which changes a viewer would notice.

## Four animals on purpose

Before trying to fix thousands of near ties, we tried four very different photographs. We tried a swan too, then settled on a bird, rabbit, dog and giraffe. Even when we used an animal’s own clear outline as a query, the camera traps often came back with a very different animal.

![Left column, the four presentation shapes rebuilt from the classroom copies. Right, their three nearest ENA24 matches from our new sample, with overlap scores.](docs/replay/four.jpg)

[In-class demo, 8 December. The original webcam and outline panels are shown here. We omitted the uncredited web photos from the public cut.](docs/replay/classroom.mp4)

On our control clip the four photographs gave zero switches within holds, yet just two of them won any held frame. The rabbit won 80 and the dog won 19.

The presentation taught us that recognizability matters. With four choices, you can learn how to get a particular answer. It also forces every awkward hand shape onto one of those four animals. We wanted the variety of wildlife photographs with some of the predictability of the classroom demo.

## How many shapes should a mirror keep?

We started with the quality-filtered sample. We compared every pair in both orientations and took the larger IoU. Starting with the highest clean score, we kept that photograph and grouped all still-available neighbours with overlap of at least 0.82 around it. This prevents a chain of similar animals from swallowing two shapes that barely resemble each other.

At this strict threshold only six pairs merged, leaving 893 representatives. Exactly one winning photo changed across all 150 frames, outside the holds. Removing duplicates alone did nothing for the measured flicker on this sample. Scores in the figure are rounded, so two different probabilities can both print as 1.000.

![Four groups of similar shapes from the replay. Each dark tile marks the retained representative. The numbers give the classifier’s clean score.](docs/replay/groups.png)

To shrink the library further we tried 12, 25, 50 and 100 **medoids**. Each is a real animal near the centre of a group. We started with the most central example and repeatedly added the least represented shape. Then we alternated assigning each example to its closest representative and choosing the member with the best mean overlap inside each group. Unlike an average of several masks, each answer still points to one photograph.

![Four held queries. The next three columns show their closest filtered outlines, followed by the top three from the chosen smaller library.](docs/replay/neighbours.png)

<!-- replay -->
[0 · Raw](docs/replay/row0.mp4)
[1 · Filtered](docs/replay/row1.mp4)
[2 · Hand](docs/replay/row2.mp4)
[3 · Four](docs/replay/row3.mp4)
[4 · Distinct](docs/replay/row4.mp4)
[5 · Medoids](docs/replay/row5.mp4)
[6 · Damper](docs/replay/row6.mp4)
<!-- end replay -->

Eight-frame strips · [Raw](docs/replay/strip0.jpg) · [Filtered](docs/replay/strip1.jpg) · [Hand](docs/replay/strip2.jpg) · [Four](docs/replay/strip3.jpg) · [Distinct](docs/replay/strip4.jpg) · [Medoids](docs/replay/strip5.jpg) · [Damper](docs/replay/strip6.jpg)

The live damper gives the previous picture a small advantage. If it is still among the top three and the new leader is ahead by less than 0.02 IoU, we keep the old picture. We report both the best available score and the score actually shown.

| Replay version | Photos | Switches | Best IoU | Shown IoU | Mean lead |
|---|---:|---:|---:|---:|---:|
| 0 · Selfie, raw | 1,456 | 20 | .5842 | .5842 | .0080 |
| 1 · Selfie, filtered | 899 | 7 | .5724 | .5724 | .0224 |
| 2 · Hand, filtered | 899 | 24 | .6508 | .6508 | .0212 |
| 3 · Hand, classroom | 4 | 0 | .5326 | .5326 | .0598 |
| 4 · Hand, distinct | 893 | 24 | .6508 | .6508 | .0212 |
| 5 · Hand, medoids | 50 | 13 | .5935 | .5935 | .0326 |
| 6 · Same 50, damper | 50 | 7 | .5935 | .5918 | .0326 |

Each row returned a match on all 150 frames. Switches count changes across 94 within-hold pairs. The last three columns average over 99 held frames. The lead is the gap between the two best distinct photos before damping. The four-photo control branched off from the filtered library. Row 4 returns to that filtered library to test grouping. Animal masks and photos in the match videos face the winning direction. We searched both orientations each time.

The raw selfie search chose an outline later rejected by Stage C on **86 of 150 frames**, including 48 of 99 held frames. The filtered search cannot return a Stage C reject. This checks consistency with our rules. No one separately audited those matches. The selfie result stayed quite steady while tracking the wrong subject.

![Same selfie frames before and after quality filtering. Each row pairs a raw winner dropped by Stage C with its replacement.](docs/replay/rejections.jpg)

![Each point uses the same fixed hand masks and the same holds. Moving left means fewer switches. Moving up means better overlap.](docs/replay/tradeoff.png)

**Why 50?** We compared several sizes because the number of choices matters to play. With 12 photos, overlap was slightly higher than with 50, but only nine species labels were available. With 25, the damper brought the switch count down to five. With 50, we got 24 labels, eight different photographs during holds and seven switches. Going to 100 bought five more labels and cost four more switches. We chose 50 for variety and steadiness. This choice was made on this recording and needs testing on other players.

| Fixed hand search | Labels | Switches, off | Switches, on | Shown IoU, on |
|---|---:|---:|---:|---:|
| 12 medoids | 9 | 13 | 9 | .6016 |
| 25 medoids | 12 | 11 | 5 | .5909 |
| 50 medoids | 24 | 13 | 7 | .5918 |
| 100 medoids | 29 | 19 | 11 | .5993 |
| 899 filtered | 61 | 24 | 16 | .6492 |

The [paired damper comparison](docs/replay/damper.csv) uses the same windows and gain of 0.02. Even without changing the library, damping took the 899-photo version from 24 to 16 switches. For the 50-photo version the mean displayed overlap fell by just 0.0017 when damping was enabled.

**Try it.** The browser mirror on the project page recomputes overlap in both directions for the 50 photos at each selected frame. It uses recorded masks and shows the immediate winner so you can scrub backwards. The standalone Gradio app ([local setup](docs/replay/try.txt)) takes webcam snapshots or uploads and includes four examples. With cached weights on an Apple M3, two CPU threads and no GPU, the first request took 7.88 seconds and the median of eight warm calls was 1.57 seconds. That includes segmentation, search and rendering, with each example measured twice. We kept SAM for snapshots and left continuous capture to the original local app.

**Walk through the library.** Start at the fox. Each time, turn the remaining silhouettes both ways and take the one that overlaps the current shape most. A signed distance field stores how far each pixel lies inside or outside the boundary. Interpolating those distances lets one outline flow into the next while the photos fade. Only the endpoints are real masks. The in-between shapes illustrate the transition.

[One trip through all 50 photographs, each visited once in greedy nearest-neighbour order.](docs/replay/walk.mp4)

## Where the resemblance breaks

![Four examples from the damped replay. Each row shows the detected hand, its normalized shape, the selected animal’s mask and the source crop.](docs/replay/failures.jpg)

At 4.9 seconds the two raised fingers do find ears, but they belong to a grey fox. At 7.3 and 13.2 seconds a sideways point and a claw both land on the same opossum. That one photograph appeared in 40 of the 99 held frames in the damped version. Stability can mean repeating a weak answer.

Try covering the fingertips. Much of the overlap remains because the palm supplies most of the area. Yet the ears, horns or beak can disappear completely. On a spread hand the gaps between fingers carry a lot of meaning. An animal’s legs can occupy some of the same pixels and still point the wrong way.

The mismatch goes back to our source material. The trap records a body crossing a scene. The puppet often contains only a head. Cleaning the database helps with stray branches, but it cannot give us a side portrait the camera never saw. **One last experiment.** Could the gaps between fingers rescue a near tie? We counted dents at least eight pixels deep relative to the convex hull of each 128-pixel outline. Among the 50 photographs within 0.02 IoU of first place, we preferred the closest dent count and broke further ties with overlap. We left damping off to isolate the change.

![Orange dots mark deep dents. Each row shows a hand, the overlap winner and the alternative. In frame 36 the new choice has ears. In frame 68 it loses the two pointing fingers.](docs/replay/parts.png)

The [tiebreak](docs/replay/parts.csv) changed 24 of 99 held answers. Switches fell from 13 to 9 and mean IoU slipped from .5935 to .5912. That is less steady than the seven switches with ordinary damping. A dent between legs counts just like a dent between ears. We left it out of the demo. A better test would compare the length, spacing and angle of protrusions, then ask people which answers they prefer across different hands, lighting and rooms.

The part of the project we would keep is the moment of discovery. A picture can fit beautifully for the wrong reason. Seeing the actual photograph beside the two shapes lets you decide whether the mirror found an animal you meant to make.

## Sources and field notes

Both wildlife datasets come from LILA BC under the [Community Data License Agreement, Permissive 1.0](https://cdla.io/permissive-1-0/). Photos are cropped, resized, occasionally reflected and shown alongside computed masks.

- [ENA24-detection](https://lila.science/datasets/ena24detection) · Yousif, Kays and He, *Dynamic Programming Selection of Object Proposals for Sequence-Level Animal Species Classification in the Wild*, 2019. The original run used the Hugging Face mirror. The replay uses the public LILA archive.
- [Snapshot Serengeti](https://lila.science/datasets/snapshot-serengeti) · Swanson and colleagues, [*Snapshot Serengeti, high-frequency annotated camera trap images of 40 mammalian species in an African savanna*](https://pmc.ncbi.nlm.nih.gov/articles/PMC4460915/), 2015. Detection boxes from [MegaDetector on LILA](https://lila.science/megadetector-results-for-camera-trap-datasets/).
- The team’s control recording and classroom demonstration appear alongside silhouettes from the original yoga tests. [Pose credits and individual licenses](docs/replay/poses.txt) list the Wikimedia Commons sources. The four classroom animal photos had no recorded sources. Their silhouettes are confined to the control comparison.
- Segmentation uses Meta SAM 2.1, MediaPipe and torchvision Faster R-CNN. DINOv2 supplies the visual features. AI coding assistance was used for implementation, analysis, visual review and the written artifact.

[Frame windows](docs/replay/holds.json) · [Detection results](docs/replay/detection.csv) · [All library sizes](docs/replay/metrics.csv) · [Grouping and selections](docs/replay/selection.json) · [Source index](docs/replay/candidates.csv)
