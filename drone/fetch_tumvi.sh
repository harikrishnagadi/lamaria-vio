#!/bin/zsh
# fetch_tumvi.sh: TUM-VI room1-6 (stereo + IMU, handheld; mocap ground truth over the whole run), 512 px EuRoC-format export
# from TUM's CDN (as visloc-rs references it), 9.9 GB of tars -> ~/paper/drone/tumvi/dataset-roomN_512_16/
cd ~/paper/drone/tumvi
for n in 1 2 3 4 5 6; do
  f=dataset-room${n}_512_16.tar; u=https://cdn3.vision.in.tum.de/tumvi/exported/euroc/512_16/$f
  want=$(curl -sIL $u | awk 'tolower($1)=="content-length:"{v=$2} END{print v+0}' | tr -d '\r')
  until [ "$(stat -f%z $f 2>/dev/null)" = "$want" ]; do curl -fsSL --retry 5 --speed-limit 20000 --speed-time 120 -C - -o $f $u || sleep 60; done
  tar -xf $f && rm -f $f && echo "$(date +%H:%M) room$n $(du -sh dataset-room${n}_512_16 | cut -f1)"
done
echo "TUMVI DONE $(date)"
