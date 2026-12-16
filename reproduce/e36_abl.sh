#!/bin/bash
# E36 pass B for one dataset: TNSW ablation arms (fresh harvest each) + 1-rep
# eval of the per-iteration snapshots of TNSW main and PIGR.
# usage: e36_abl.sh <tag>
tag=$1
R=/mnt/greentoken-data/home/ailab/e36
BIN=$R/bin
DATA=$R/data
base=$DATA/${tag}_base.fvecs; q=$DATA/${tag}_q1k.fvecs; gt=$DATA/${tag}_gt1k.ivecs
d=$R/out/$tag
EFS=16,24,32,48,64,96,128,192
NC=18
PIN="taskset -c 0-17"
export OMP_NUM_THREADS=$NC OMP_WAIT_POLICY=PASSIVE
exec > >(tee -a $R/logs/$tag.abl.log) 2>&1
T() { local name=$1; shift; if [ -f $d/.ok_$name ]; then echo "=== [$tag] $name SKIP (done earlier)"; return 0; fi; echo "=== [$tag] $name START $(date -u +%FT%TZ) rss_sampler=2s"; /usr/bin/time -v -o $d/mem.$name.txt $PIN "$@" & local cpid=$!; ( trss() { local p=$1 t=0 c; for c in $(pgrep -P $p 2>/dev/null); do t=$((t + $(trss $c))); done; t=$((t + $(awk '/VmRSS/{print $2}' /proc/$p/status 2>/dev/null))); echo $t; }; while kill -0 $cpid 2>/dev/null; do s=0; for r in $(pgrep -P $cpid 2>/dev/null); do s=$((s + $(trss $r))); done; echo "$(date -u +%s) $s" >> $d/mem.$name.csv; sleep 2; done ) & wait $cpid; local rc=$?; grep -E "Elapsed|User time|System time|Maximum resident" $d/mem.$name.txt | tr -s '\t ' ' ' | tr '\n' ';'; echo; sort -k2 -n $d/mem.$name.csv | tail -1 | sed 's/^/rss_peak_sampled_kB(tree)=/'; echo "=== [$tag] $name END rc=$rc $(date -u +%FT%TZ)"; touch $d/.ok_$name; sync; }

echo "##### E36 ABL $tag BEGIN $(date -u +%FT%TZ)"
while [ ! -f $d/DONE ]; do sleep 60; done
: > $d/eval_abl.txt
for arm in add_only gate_off split2 split4; do
  T tnsw_$arm env TNSW_PQDIR=$d/pq $BIN/tnsw_online v4 $base $d/tnsw_$arm 16 96 $NC $arm 1000 1234
  # add_only/gate_off use the fixed-trail-amount schedule and may abort (exit 3) on a bad predicted amount
  if [ -f $d/.ok_tnsw_$arm ] && [ ! -f $d/tnsw_$arm/ref.idx ]; then
    echo "=== [$tag] tnsw_$arm no ref.idx (schedule MERGE-ABORT?): rerun once with TNSW_MERGE_DELTA=0.3"
    rm -f $d/.ok_tnsw_$arm; mv $d/mem.tnsw_$arm.txt $d/mem.tnsw_$arm.abort.txt; mv $d/mem.tnsw_$arm.csv $d/mem.tnsw_$arm.abort.csv
    T tnsw_$arm env TNSW_MERGE_DELTA=0.3 TNSW_PQDIR=$d/pq $BIN/tnsw_online v4 $base $d/tnsw_$arm 16 96 $NC $arm 1000 1234
  fi
  md5sum $d/tnsw_$arm/ref.idx
  echo "########## tnsw_$arm rep 1" | tee -a $d/eval_abl.txt
  $PIN $BIN/tnsw_online eval $base $d/tnsw_$arm/ref.idx $q $gt $EFS 2>&1 | tee -a $d/eval_abl.txt
done
echo "=== [$tag] SNAPSHOT evals (1 rep each) $(date -u +%FT%TZ)"
: > $d/eval_snap.txt
for s in $d/tnsw_main/snap/iter*.idx $d/pigr/snap/iter*.idx; do
  n=$(echo $s | sed "s#$d/##; s#/#_#; s#\.idx##")
  echo "########## $n rep 1" | tee -a $d/eval_snap.txt
  $PIN $BIN/tnsw_online eval $base $s $q $gt $EFS 2>&1 | tee -a $d/eval_snap.txt
done
echo "##### E36 ABL $tag END $(date -u +%FT%TZ)"
touch $d/DONE_ABL
