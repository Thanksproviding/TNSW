#!/bin/bash
# E36 master: run the remaining datasets in order; a dataset starts when its
# three data files exist and a <tag>.ok marker has been dropped by the uploader.
# usage: run <tag> <nlist> <pigr_iters>
# PIGR iteration cap: 8 (4 prune + 4 add) for every dataset (user order
# 2026-12-11). The PIGR paper (Sec. 5.3) reports that most gains are realized
# within the first 4-8 iterations. sift1m was started by hand with 14; its
# cell is made an 8-iteration cell by pigr8_sift1m.sh (pigr.idx := snap/iter8.idx).
R=/mnt/greentoken-data/home/ailab/e36
exec >> $R/logs/master.log 2>&1
run() { # tag nlist pigr_iters
  local tag=$1 nlist=$2 pit=$3
  while [ ! -f $R/data/$tag.ok ]; do echo "$(date -u +%T) waiting for $tag.ok"; sleep 60; done
  if [ -f $R/out/$tag/DONE ]; then echo "$(date -u +%T) $tag already done"; return; fi
  echo "$(date -u +%FT%TZ) START $tag pigr_iters=$pit"
  bash $R/e36_run.sh $tag $nlist $pit
  echo "$(date -u +%FT%TZ) END $tag rc=$?"
}
echo "master up $(date -u +%FT%TZ)"
# a cell started by hand owns the cores until it ends
while pgrep -f "e36_run.sh" >/dev/null; do sleep 30; done
run mnist 256 8
bash $R/e36_abl.sh mnist
run deep1m 1024 8
run gist1m 1024 8
run dbpedia1m 1024 8
run sift10m 4096 8
echo "ALL A DONE $(date -u +%FT%TZ)"
