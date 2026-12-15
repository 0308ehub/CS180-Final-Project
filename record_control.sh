#!/bin/zsh
# Record a plain control clip for the replay, with a live mirrored preview window.
# The saved file is the raw camera feed with nothing drawn on it.
#   ./record_control.sh              record 15 s to control/hands.mp4 (preview shows the green hand box)
#   ./record_control.sh 50 yoga      record 50 s to control/yoga.mp4 (whole body, no box)
# If control/<name>_cues.txt exists, a voice reads each cue at its time ("<seconds> <text>" per line),
# so you can hold poses away from the keyboard. The same file tells the replay where each pose is.
# Stop the webcam in the app first. To stop early, press Ctrl-C in the terminal (closing the preview window can cut the file short).
set -e
cd "$(dirname "$0")"
seconds=${1:-15}
name=${2:-hands}
mkdir -p control
out="control/${name}.mp4"
cues="control/${name}_cues.txt"

if [[ $name == hands* ]]; then
  # The box matches config.yaml person.center_box (width_frac 0.5, height_frac 0.6, centered).
  preview="drawbox=x=iw*0.25:y=ih*0.2:w=iw*0.5:h=ih*0.6:color=green:t=4,hflip"
  echo "Recording ${seconds}s to ${out}. Keep your hands inside the green box."
else
  preview="hflip"
  echo "Recording ${seconds}s to ${out}. Keep your whole body in frame, side-on to the camera."
fi

cue_pid=""
if [[ -f $cues ]]; then
  echo "Reading cues from ${cues}."
  (
    start=$SECONDS
    while read -r t text; do
      [[ -z $t || $t == \#* ]] && continue
      while (( SECONDS - start < t )); do sleep 0.1; done
      say "$text" &
    done < "$cues"
    wait
  ) &
  cue_pid=$!
  trap '[[ -n $cue_pid ]] && kill $cue_pid 2>/dev/null; pkill -x say 2>/dev/null; true' EXIT INT
fi

# The preview is mirrored like the app; the saved clip is not.
# Saved at 10 fps and 640 px wide: the app's pipeline works at 640 px (app.live.max_side), so more is wasted.
ffmpeg -hide_banner -loglevel error -y \
  -t "$seconds" -f avfoundation -framerate 30 -video_size 1280x720 -pixel_format nv12 -i "0" \
  -filter_complex "[0:v]split[cam][pv];[cam]fps=10,scale=640:-2[raw];[pv]${preview},scale=640:-2[prev]" \
  -map "[raw]" -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p "$out" \
  -map "[prev]" -c:v rawvideo -pix_fmt yuv420p -f nut - \
  | ffplay -autoexit -hide_banner -loglevel error -window_title "control clip: ${name}" -
echo "Saved ${out}"
