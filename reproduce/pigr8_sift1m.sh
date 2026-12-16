#!/bin/bash
# sift1m was started by hand with PIGR iterations=14. User order (2026-12-11):
# every cell is an 8-iteration PIGR cell (4 prune + 4 add). The run to 14 is
# kept as plateau evidence; after the process exits, the cell's pigr.idx
# becomes the snapshot taken after iteration 8.
R=/mnt/greentoken-data/home/ailab/e36; d=$R/out/sift1m
while pgrep -f "pigr_box2 refine" >/dev/null; do sleep 5; done
sleep 3
[ -f $d/pigr/snap/iter8.idx ] || { echo "iter8.idx missing, nothing done"; exit 1; }
[ -f $d/pigr.idx ] && cp -p $d/pigr.idx $d/pigr14.idx
cp $d/pigr/snap/iter8.idx $d/pigr.idx
cw=$(grep -E "\[e36 round\] iter=8 " $R/logs/sift1m.log | tail -1 | sed 's/.*cum_wall=\([0-9.]*\).*/\1/')
t0=$(head -1 $d/mem.pigr.csv | cut -d' ' -f1)
t8=$(awk -v a=$t0 -v c=$cw 'BEGIN{printf "%d", a+c+3}')
pk=$(awk -v t=$t8 '$1<=t' $d/mem.pigr.csv | sort -k2 -n | tail -1)
N=$d/PIGR_8ROUNDS_NOTE.txt
{
echo "sift1m PIGR: THIS CELL IS AN 8-ITERATION CELL (4 prune + 4 add), user order 2026-12-11."
echo "pigr.idx  = snapshot after iteration 8  md5 $(md5sum $d/pigr.idx | cut -c1-32)"
echo "pigr14.idx = index after the full 14-iteration run md5 $(md5sum $d/pigr14.idx 2>/dev/null | cut -c1-32) (plateau evidence only)"
echo "PIGR refine wall to the end of iteration 8 = cum_wall ${cw} s (refiner start -> end of iter-8 add; excludes process load and final save)."
echo "Sampled process-tree RSS up to iteration 8 (epoch <= $t8): peak ${pk} kB. mem.pigr.txt / whole csv = the 14-iteration run."
echo "swap done $(date -u +%FT%TZ)"
} > $N
cat $N
