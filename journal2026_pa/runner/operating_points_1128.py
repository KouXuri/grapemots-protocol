#!/usr/bin/env python3
"""Confidence operating points of one detector (ledger 10.28.17, "第三轮审稿", rule O, written before the run).

A stored dump at sigma 3072 is filtered at confidence 0.25 (the paper's setting), 0.35, 0.45 and 0.55 before
BoT-SORT; the tracker configuration (cfg/trackers/botsort_gmc.yaml, cached GMC warps) and everything else stay as
in tools/error_sources_1120.py, whose functions are used unchanged. Per threshold: the TIDE typing of all annotated
frames (true positives at IoU 0.5 one to one; localisation, suppressed localisation and background errors as false
positives) and P, U, D, M and e at intervals 1, 2, 4 and 8.
Check: threshold 0.25 must reproduce the stored 'none' arm of the same dump (--check, the P of each interval).

    .venv/bin/python tools/operating_points_1128.py --dets DUMP --tag TAG --out runs/pa_review_1128/op \
        [--check SUBSTITUTION_OR_REPLAY_JSON]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "tools")
import error_sources_1120 as es  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dets", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--check")
ap.add_argument("--thresholds", type=float, nargs="+", default=[0.25, 0.35, 0.45, 0.55])
a = ap.parse_args()
out = Path(a.out) / f"{a.tag}.json"
if out.exists():
    sys.exit(0)
d, frames0 = es.load_dump(a.dets)
v = d["video"]
hw = es.size_of(v)
G_full = len({g for f in frames0 for g in f["gt_ids"]})
res = dict(video=v, imgsz=d["imgsz"], dets=a.dets, weights=d["weights"], dump_conf=d.get("conf"), G_full=G_full,
           thresholds={})
for t in a.thresholds:
    assert t >= max(0.25, d.get("conf", 0.25)) - 1e-9, t
    frames = []
    for f in frames0:
        keep = [i for i, sc in enumerate(f["scores"]) if sc >= t]
        frames.append(dict(f, boxes=[f["boxes"][i] for i in keep], scores=[f["scores"][i] for i in keep]))
    stats = es.frame_stats(frames)
    det = stats["tp"] + stats["loc"] + stats["loc_extra"] + stats["bkg"]
    arms = {}
    for delta in (1, 2, 4, 8):
        warps = np.load(es.gmc_cache(v, delta))
        rec = es.track(frames[::delta], warps, hw)
        rec["video"] = v
        tt = es.decompose(rec, 0.5, 1)
        arms[str(delta)] = dict(P=tt["P"], U=tt["U"], D=tt["D"], M=tt["M"] + G_full - tt["G"],
                                e=(tt["P"] - G_full) / G_full)
    res["thresholds"][f"{t:.2f}"] = dict(stats=stats, detections=det, precision=stats["tp"] / det if det else None,
                                         arms=arms)
    print(f"{a.tag} t{t:.2f}: recall {stats['recall_iou50']} precision {stats['tp'] / max(det, 1):.4f} "
          f"e15 {arms['1']['e']:+.3f} D15 {arms['1']['D']}", flush=True)
if a.check:
    ref = json.loads(Path(a.check).read_text())
    got = res["thresholds"]["0.25"]["arms"]
    want = {k: (x["values"]["none"]["P"] if "values" in x else x["none"]["P"]) for k, x in ref["arms"].items()}
    res["check"] = dict(file=a.check, want=want, got={k: got[k]["P"] for k in want},
                        same=all(got[k]["P"] == want[k] for k in want))
    assert res["check"]["same"], res["check"]
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=1))
