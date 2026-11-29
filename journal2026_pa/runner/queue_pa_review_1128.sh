#!/usr/bin/env bash
# Checks O and A of the third review round (ledger 10.28.17, "第三轮审稿"; rules written before the run).
# CPU only. Run on raptor in its own tmux server:  tmux -L pa_review new -d -s pa_review_1128 'bash tools/queue_pa_review_1128.sh'
set -u
cd /home/kou/my_env/yolo26
OUT=runs/pa_review_1128
mkdir -p "$OUT/op" "$OUT/logs" "$OUT/oracle_deepocsort_noemb/tracks"
echo "{\"state\": \"running\", \"started\": \"$(date '+%F %T %Z')\"}" > "$OUT/status.json"

# A: Deep OC-SORT without appearance embeddings on the reference boxes, eleven videos, one at a time
(
  for v in NoPathPlanning_1 NoPathPlanning_2 NoPathPlanning_3 PathPlanning_1 PathPlanning_2 PathPlanning_3 \
           PathPlanning_4 PathPlanning_5 PathPlanning_6 PathPlanning_7 PathPlanning_8; do
    OMP_NUM_THREADS=2 nice -n 10 /home/kou/my_env/boxmot_venv/bin/python tools/deepocsort_noemb_1128.py \
      --dets "runs/error_sources_1120/oracle_strongsort/dets/${v}_s0.json" \
      --out-dir "$OUT/oracle_deepocsort_noemb/tracks" > "$OUT/logs/A_${v}.log" 2>&1 || echo "A $v failed" >> "$OUT/failed.txt"
  done
  touch "$OUT/A.done"
) &

# O: confidence operating points, six YOLO26s sets x seven vines at sigma 3072, five at a time
JOBS="$OUT/op_jobs.txt"; : > "$JOBS"
for v in PathPlanning_2 PathPlanning_3 PathPlanning_4 PathPlanning_5 PathPlanning_6 PathPlanning_7 PathPlanning_8; do
  echo "whole_s0__${v} runs/wholeframe_strongsort_1119/dets/${v}_s3072.json runs/error_sources_1120/substitution/whole_s0/whole_s0__${v}_s3072.json" >> "$JOBS"
  for s in crop_s0 crop_s1 crop_s2 whole_s1 whole_s2; do
    if [ "$s" = crop_s2 ] && [ "$v" = PathPlanning_4 ]; then   # the batch-8 retrain that replaced this checkpoint
      echo "${s}__${v} runs/pa_followup_1124/r/dets/r_s2__PathPlanning_4_s3072.json runs/pa_followup_1124/r/replay/r_s2__PathPlanning_4_s3072.json" >> "$JOBS"
    else
      echo "${s}__${v} runs/error_sources_1120/dets/${s}__${v}_s3072.json runs/error_sources_1120/substitution/other/${s}__${v}_s3072.json" >> "$JOBS"
    fi
  done
done
xargs -P 5 -L 1 bash -c 'OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python tools/operating_points_1128.py --tag "$0" --dets "$1" \
  --check "$2" --out runs/pa_review_1128/op > runs/pa_review_1128/logs/O_$0.log 2>&1 || echo "O $0 failed" >> runs/pa_review_1128/failed.txt' < "$JOBS"
touch "$OUT/O.done"
wait
echo "{\"state\": \"completed\", \"finished\": \"$(date '+%F %T %Z')\"}" > "$OUT/status.json"
