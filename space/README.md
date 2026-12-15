---
title: Trail Cam Mirror
emoji: 🦌
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
---

# Trail Cam Mirror

Hold a hand puppet in the centre of a webcam snapshot, upload an image or pick one of the four example frames. Press **Find my animal**. The orange mask shows which pixels the system chose. The pair of silhouettes shows how well the best animal fits. A high score can still miss the gesture you intended.

This CPU edition runs one request at a time. The first use downloads MediaPipe Hand Landmarker and Meta SAM 2.1 Hiera Small. We use the wrist and knuckles as positive point prompts and fall back to a fixed centre box. After normalization we compare the query against both orientations of each selected camera-trap mask. The app returns the highest intersection over union. Some photos are reflected for display. The app processes images server-side and does not add them to the library. Gradio can cache uploads and outputs.

## Local use

Use Python 3.11 in this directory.

```bash
python -m pip install -r requirements.txt
python app.py
python benchmark.py
```

## Credits

UC Berkeley CS180, Fall 2026. The four examples come from the team’s control recording. The model code is shared with the research app. Wildlife data was cropped, resized, segmented and selected by the project team. The original dataset and image ID for each photo appear in `animals.json`. Both datasets are distributed by LILA BC under the [Community Data License Agreement – Permissive 1.0](https://cdla.io/permissive-1-0/).

- [ENA24-detection](https://lila.science/datasets/ena24detection). Yousif H, Kays R, He Z. Dynamic Programming Selection of Object Proposals for Sequence-Level Animal Species Classification in the Wild. IEEE Transactions on Circuits and Systems for Video Technology, 2019.
- [Snapshot Serengeti](https://lila.science/datasets/snapshot-serengeti). Swanson AB, Kosmala M, Lintott CJ, Simpson RJ, Smith A, Packer C. [Snapshot Serengeti, high-frequency annotated camera trap images of 40 mammalian species in an African savanna](https://pmc.ncbi.nlm.nih.gov/articles/PMC4460915/). Scientific Data 2, 150026 (2015). Detections from MegaDetector v1000-redwood on LILA BC.

## Sample and timing

The library contains 35 Serengeti and 15 ENA24 crops selected from 899 rule- and classifier-filtered silhouettes. We retained one representative for each group at 0.82 mirrored overlap, then clustered the 893 representatives into 50 medoids. Some ENA24 images feature domestic animals.

In a local run on an Apple M3 using two CPU threads, the first call with cached model files took 7.875 s. The warm median was 1.566 s across two passes over the four example frames. This measures the Python function including segmentation, both orientations of the search and rendering. Hosted latency depends on the server, downloads and queue.
