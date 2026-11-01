#!/bin/zsh
# fetch_euroc2.sh: EuRoC families as whole resumable downloads (one request each), flights extracted, family zip deleted
sleep ${EUROC_WAIT:-0}   # the server restricted this IP for "heavy scraping": give the restriction time to lapse
B=https://www.research-collection.ethz.ch/server/api/core/bitstreams; E=~/paper/drone/euroc; mkdir -p $E/_family
fam=(vicon_room1:02ecda9a-298f-498b-970c-b7c44334d880:6042263426:"V1_01_easy V1_02_medium V1_03_difficult"
     vicon_room2:ea12bc01-3677-4b4c-853d-87c7870b8c44:0:"V2_01_easy V2_02_medium V2_03_difficult"
     machine_hall:7b2419c1-62b5-4714-b7f8-485e5fe3e5fe:12683729426:"MH_01_easy MH_02_easy MH_03_medium MH_04_difficult MH_05_difficult")
for f in $fam; do
  IFS=: read name id size seqs <<< "$f"; z=$E/_family/$name.zip
  until curl -fsSL --retry 10 --retry-delay 60 --speed-limit 20000 --speed-time 120 -C - -o $z $B/$id/content && unzip -tq $z > /dev/null 2>&1; do echo "$(date +%H:%M) $name retry at $(( $(stat -f%z $z 2>/dev/null || echo 0) / 1000000 )) MB"; sleep 3600; done   # the server answers 429 for long stretches; frequent retries keep it blocked
  echo "$(date +%H:%M) $name downloaded $(( $(stat -f%z $z) / 1000000 )) MB"
  python3 ~/paper/lamaria_code/drone/euroc_family.py $z $E ${=seqs} && rm -f $z
done
echo "EUROC DONE $(date)"
