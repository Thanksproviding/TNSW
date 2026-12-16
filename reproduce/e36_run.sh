#!/bin/bash
# E36 main cell for one dataset: HNSW -> TNSW(main) -> PIGR(14 it) -> NSG -> IVFPQ,
# then 5 interleaved eval reps. Budget: cores 0-17, 18 threads, no GPU.
# usage: e36_run.sh <tag> [nlist] [pigr_iters]
tag=$1; nlist=${2:-1024}; PIT=${3:-14}
R=/mnt/greentoken-data/home/ailab/e36
BIN=$R/bin
DATA=$R/data
base=$DATA/${tag}_base.fvecs; q=$DATA/${tag}_q1k.fvecs; gt=$DATA/${tag}_gt1k.ivecs
d=$R/out/$tag
EFS=16,24,32,48,64,96,128,192
NPROBES=1,2,4,8,16,32,64,128,256
NC=18
PIN="taskset -c 0-17"
export OMP_NUM_THREADS=$NC OMP_WAIT_POLICY=PASSIVE
mkdir -p $d/hnsw
exec > >(tee -a $R/logs/$tag.log) 2>&1
T() { local name=$1; shift; if [ -f $d/.ok_$name ]; then echo "=== [$tag] $name SKIP (done earlier)"; return 0; fi; echo "=== [$tag] $name START $(date -u +%FT%TZ) rss_sampler=2s"; /usr/bin/time -v -o $d/mem.$name.txt $PIN "$@" & local cpid=$!; ( trss() { local p=$1 t=0 c; for c in $(pgrep -P $p 2>/dev/null); do t=$((t + $(trss $c))); done; t=$((t + $(awk '/VmRSS/{print $2}' /proc/$p/status 2>/dev/null))); echo $t; }; while kill -0 $cpid 2>/dev/null; do s=0; for r in $(pgrep -P $cpid 2>/dev/null); do s=$((s + $(trss $r))); done; echo "$(date -u +%s) $s" >> $d/mem.$name.csv; sleep 2; done ) & wait $cpid; local rc=$?; grep -E "Elapsed|User time|System time|Maximum resident" $d/mem.$name.txt | tr -s '\t ' ' ' | tr '\n' ';'; echo; sort -k2 -n $d/mem.$name.csv | tail -1 | sed 's/^/rss_peak_sampled_kB(tree)=/'; echo "=== [$tag] $name END rc=$rc $(date -u +%FT%TZ)"; touch $d/.ok_$name; sync; }

echo "##### E36 $tag BEGIN $(date -u +%FT%TZ) host=$(hostname) nproc=$(nproc) pigr_iters=$PIT nlist=$nlist"
echo "md5 base/q/gt:"; md5sum $q $gt; stat -c '%s %n' $base

T hnsw   env TNSW_NOBOX=1 TNSW_NOREC=1 $BIN/tnsw_online $base $d/hnsw 16 96 dummy $NC 2
md5sum $d/hnsw/final.idx

T tnsw_main env TNSW_PQDIR=$d/pq $BIN/tnsw_online v4 $base $d/tnsw_main 16 96 $NC main 1000 1234
# fixed-trail-amount schedule with chunk merging aborts (exit 3) when the predicted amount is too far off
if [ -f $d/.ok_tnsw_main ] && [ ! -f $d/tnsw_main/ref.idx ]; then
  echo "=== [$tag] tnsw_main no ref.idx (schedule MERGE-ABORT?): rerun once with TNSW_MERGE_DELTA=0.3"
  rm -f $d/.ok_tnsw_main; mv $d/mem.tnsw_main.txt $d/mem.tnsw_main.abort.txt; mv $d/mem.tnsw_main.csv $d/mem.tnsw_main.abort.csv
  T tnsw_main env TNSW_MERGE_DELTA=0.3 TNSW_PQDIR=$d/pq $BIN/tnsw_online v4 $base $d/tnsw_main 16 96 $NC main 1000 1234
fi
md5sum $d/tnsw_main/aggr_b*.bin $d/tnsw_main/pq.fvecs $d/tnsw_main/pgt.ivecs $d/tnsw_main/ref.idx

T pigr  env PIGR_SNAP_DIR=$d/pigr/snap $BIN/pigr_box2 refine $base $q $gt $d/hnsw/final.idx $d/pigr.idx $NC $PIT $d/pigr.csv
md5sum $d/pigr.idx

T nsg   $BIN/nsg_online build $base $d/nsg.idx 64 256 $NC
md5sum $d/nsg.idx

M=32; [ "$tag" = mnist ] && M=28
T ivfpq python3 $BIN/ivfpq.py build $base $d/ivf.idx $nlist $M 8 $NC
md5sum $d/ivf.idx

echo "=== [$tag] EVAL 5 interleaved reps $(date -u +%FT%TZ)"
declare -A EC
EC[hnsw]="$BIN/tnsw_online eval $base $d/hnsw/final.idx $q $gt $EFS"
EC[tnsw_main]="$BIN/tnsw_online eval $base $d/tnsw_main/ref.idx $q $gt $EFS"
EC[pigr]="$BIN/tnsw_online eval $base $d/pigr.idx $q $gt $EFS"
EC[nsg]="$BIN/nsg_online eval $base $d/nsg.idx $q $gt $EFS"
EC[ivfpq]="python3 $BIN/ivfpq.py eval $d/ivf.idx $q $gt $NPROBES"
: > $d/eval.txt
for rep in 1 2 3 4 5; do
  for m in hnsw tnsw_main pigr nsg ivfpq; do
    echo "########## $m rep $rep" | tee -a $d/eval.txt
    $PIN ${EC[$m]} 2>&1 | tee -a $d/eval.txt
  done
done
echo "##### E36 $tag END $(date -u +%FT%TZ)"
touch $d/DONE
