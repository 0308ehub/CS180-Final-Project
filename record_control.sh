#!/bin/zsh
# Record the plain control clip for the replay, with a live preview window that shows the green guide box.
# The saved file is the raw camera feed with no box drawn on it; only the preview has the box.
#   ./record_control.sh            record 15 s to control/hands.mp4
#   ./record_control.sh 15 body    record 15 s to control/body.mp4
# Stop the webcam in the app first. To stop early, press Ctrl-C in the terminal (closing the preview window can cut the file short).
set -e
cd "$(dirname "$0")"
seconds=${1:-15}
name=${2:-hands}
mkdir -p control
out="control/${name}.mp4"
echo "Recording ${seconds}s to ${out}. Keep your hands inside the green box."
# The box matches config.yaml person.center_box (width_frac 0.5, height_frac 0.6, centered).
# The preview is mirrored like the app; the saved clip is not.
# Saved at 10 fps and 640 px wide: the app's pipeline works at 640 px (app.live.max_side), so more is wasted.
ffmpeg -hide_banner -loglevel error -y \
  -t "$seconds" -f avfoundation -framerate 30 -video_size 1280x720 -i "0" \
  -filter_complex "[0:v]split[cam][pv];[cam]fps=10,scale=640:-2[raw];[pv]drawbox=x=iw*0.25:y=ih*0.2:w=iw*0.5:h=ih*0.6:color=green:t=4,hflip,scale=640:-2[prev]" \
  -map "[raw]" -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p "$out" \
  -map "[prev]" -c:v rawvideo -pix_fmt yuv420p -f nut - \
  | ffplay -autoexit -hide_banner -loglevel error -window_title "control clip: hands in the green box" -
echo "Saved ${out}"
