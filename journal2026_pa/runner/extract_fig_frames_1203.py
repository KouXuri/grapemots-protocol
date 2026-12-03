#!/usr/bin/env python3
"""Frames for the data figure of the PA manuscript (Fig. 1), cut on raptor where the GrapeMOTS imagery is.

Four annotated frames, downscaled to 1600 pixels wide, with their reference boxes in the downscaled pixels:
PathPlanning_8 (15 Hz annotation) at processed-frame indices 20, 92 and 170 (1.3, 6.1 and 11.3 s), chosen because
reference trajectory 1042, the largest of the trajectories that leave the annotation for at least 30 frames, is
annotated in the first and third and not in the second; and NoPathPlanning_1 at index 600 (a frontal pass).
Writes runs/pa_fig_1203/{video}_{index}.jpg and frames.json. GrapeMOTS: CC BY 4.0, Ariza-Sentis et al. (2024).
    .venv/bin/python cadence_journal_1119/tools/extract_fig_frames_1203.py      (on raptor)
"""
import json
from pathlib import Path

import cv2

ROOT = Path("/home/kou/my_env/yolo26")
OUT = ROOT / "runs/pa_fig_1203"
OUT.mkdir(parents=True, exist_ok=True)
W = 1600
SRC = {"PathPlanning_8": ROOT / "runs/wholeframe_strongsort_1119/dets/PathPlanning_8_s3072.json",
       "NoPathPlanning_1": ROOT / "runs/error_sources_1120/oracle_strongsort/dets/NoPathPlanning_1_s0.json"}
PICK = [("PathPlanning_8", 20), ("PathPlanning_8", 92), ("PathPlanning_8", 170), ("NoPathPlanning_1", 600)]
meta = []
dumps = {v: json.loads(p.read_text())["frames"] for v, p in SRC.items()}
for v, i in PICK:
    f = dumps[v][i]
    img = cv2.imread(f["path"])
    h, w = img.shape[:2]
    s = W / w
    small = cv2.resize(img, (W, round(h * s)), interpolation=cv2.INTER_AREA)
    name = f"{v}_{i}.jpg"
    cv2.imwrite(str(OUT / name), small, [cv2.IMWRITE_JPEG_QUALITY, 95])
    meta.append(dict(video=v, index=i, frame=f["name"], file=name, width=W, height=small.shape[0], scale=s,
                     gt_ids=[int(g) for g in f["gt_ids"]], gt_boxes=[[round(x * s, 2) for x in b] for b in f["gt_boxes"]]))
(OUT / "frames.json").write_text(json.dumps(meta, indent=1))
print([(m["video"], m["index"], m["frame"], len(m["gt_ids"]), 1042 in m["gt_ids"]) for m in meta])
