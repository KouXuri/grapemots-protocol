#!/usr/bin/env python3
"""Contact sheets of ownerless tracks for a visual spot check (ledger 10.28.17, "第三轮审稿", rule V, written before
the run).

Seed-0 whole-frame detections at sigma 3072 and 15 Hz under the default tracker (the per-frame tracks kept by the
substitution, runs/error_sources_1120/substitution/whole_s0/whole_s0__{video}_s3072_d1_none.json). A track is
ownerless when it never matches a reference box at IoU >= 0.5 (frame_matches, the decomposition's rule). Twenty
ownerless tracks per video are drawn at random (seed 0); each tile shows the whole frame at the middle of the track's
life with the track box (yellow) and every reference box of that frame (cyan), and a crop around the track box.
    .venv/bin/python tools/ownerless_sheet_1128.py PathPlanning_6 PathPlanning_8
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/kou/my_env/yolo26")
sys.path.insert(0, str(ROOT / "tools"))
from decompose_count_error import frame_matches  # noqa: E402

OUT = ROOT / "runs/pa_review_1128/ownerless"
OUT.mkdir(parents=True, exist_ok=True)
N = 20
TILE_H = 400


def tile(img, box, gts, label):
    h, w = img.shape[:2]
    full = img.copy()
    for g in gts:
        cv2.rectangle(full, tuple(map(int, g[:2])), tuple(map(int, g[2:])), (255, 255, 0), 6)
    cv2.rectangle(full, tuple(map(int, box[:2])), tuple(map(int, box[2:])), (0, 255, 255), 10)
    left = cv2.resize(full, (int(TILE_H * w / h), TILE_H))
    bw, bh = box[2] - box[0], box[3] - box[1]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half = max(bw, bh) * 1.6 + 60
    x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
    x1, y1 = int(min(w, cx + half)), int(min(h, cy + half))
    crop = img[y0:y1, x0:x1].copy()
    for g in gts:
        cv2.rectangle(crop, (int(g[0] - x0), int(g[1] - y0)), (int(g[2] - x0), int(g[3] - y0)), (255, 255, 0), 2)
    cv2.rectangle(crop, (int(box[0] - x0), int(box[1] - y0)), (int(box[2] - x0), int(box[3] - y0)), (0, 255, 255), 3)
    crop = cv2.resize(crop, (TILE_H, TILE_H)) if crop.size else np.zeros((TILE_H, TILE_H, 3), np.uint8)
    t = np.concatenate([left, crop], axis=1)
    cv2.putText(t, label, (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
    return t


for video in sys.argv[1:]:
    rec = json.loads((ROOT / f"runs/error_sources_1120/substitution/whole_s0/whole_s0__{video}_s3072_d1_none.json")
                     .read_text())["videos"][0]
    dump = json.loads((ROOT / f"runs/wholeframe_strongsort_1119/dets/{video}_s3072.json").read_text())
    path = {f["name"]: f["path"] for f in dump["frames"]}
    owned, life = set(), defaultdict(list)
    for fi, (pb, pi, gb, gi) in enumerate(zip(rec["frame_predicted_boxes"], rec["frame_predicted_ids"],
                                              rec["frame_gt_boxes"], rec["frame_gt_ids"])):
        for p, b in zip(pi, pb):
            life[p].append((fi, b))
        if pi:
            owned.update(p for p, _ in frame_matches(pb, pi, gb, gi, 0.5))
    ownerless = sorted(p for p in life if p not in owned)
    pick = sorted(random.Random(0).sample(ownerless, min(N, len(ownerless))))
    tiles, meta = [], []
    for i, p in enumerate(pick, 1):
        fi, box = life[p][len(life[p]) // 2]
        img = cv2.imread(path[rec["frame_names"][fi]])
        tiles.append(tile(img, box, rec["frame_gt_boxes"][fi], f"{i}  track {p}  {len(life[p])} fr"))
        meta.append(dict(n=i, track=p, frames=len(life[p]), frame=rec["frame_names"][fi], box=[round(x, 1) for x in box]))
    for k in range(0, len(tiles), 4):                   # four tracks per sheet, one per row
        cv2.imwrite(str(OUT / f"{video}_{k // 4 + 1}.jpg"), np.concatenate(tiles[k:k + 4], axis=0),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
    (OUT / f"{video}.json").write_text(json.dumps(dict(video=video, tracks=len(life), ownerless=len(ownerless),
                                                       sampled=meta), indent=1))
    print(video, "tracks", len(life), "ownerless", len(ownerless), "sampled", len(pick))
