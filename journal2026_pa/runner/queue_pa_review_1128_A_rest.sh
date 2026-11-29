# Check A of the third review round, rerun in parallel (2026-11-28 22:31 JST): the sequential loop of
# queue_pa_review_1128.sh was stopped after it had started NoPathPlanning_1, which was then rerun on its own;
# these are the other ten videos, five at a time. Outputs are per video and per interval, so the split changes nothing.
cd /home/kou/my_env/yolo26
OUT=runs/pa_review_1128
printf "%s\n" NoPathPlanning_2 NoPathPlanning_3 PathPlanning_1 PathPlanning_2 PathPlanning_3 PathPlanning_4 PathPlanning_5 PathPlanning_6 PathPlanning_7 PathPlanning_8 | \
  xargs -P 5 -I{} bash -c "OMP_NUM_THREADS=2 nice -n 10 /home/kou/my_env/boxmot_venv/bin/python tools/deepocsort_noemb_1128.py --dets runs/error_sources_1120/oracle_strongsort/dets/{}_s0.json --out-dir $OUT/oracle_deepocsort_noemb/tracks > $OUT/logs/A_{}.log 2>&1 || echo \"A {} failed\" >> $OUT/failed.txt"
while [ $(ls $OUT/oracle_deepocsort_noemb/tracks/*.json 2>/dev/null | wc -l) -lt 44 ]; do sleep 20; done
touch $OUT/A.done
echo "{\"state\": \"completed\", \"finished\": \"$(date +%F\ %T\ %Z)\"}" > $OUT/status.json
