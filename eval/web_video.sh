#!/bin/bash
# Chromium builds without H.264 support need an alternate source.
set -eu
for file in docs/replay/*.mp4; do
    out=${file%.mp4}.webm
    if [ "$file" -nt "$out" ]; then
        ffmpeg -loglevel error -y -i "$file" -an -c:v libvpx-vp9 -b:v 0 -crf 31 \
            -row-mt 1 -threads 4 -speed 4 -pix_fmt yuv420p "${out%.webm}.tmp.webm"
        mv "${out%.webm}.tmp.webm" "$out"
    fi
done
