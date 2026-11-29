#!/usr/bin/env python3
"""Readout of the two runs of the third review round (ledger 10.28.17, "第三轮审稿"; rules written before the runs).

O  confidence operating points: runs/pa_review_1128/op/{set}__{video}.json (tools/operating_points_1128.py), six YOLO26s
   sets at sigma 3072, thresholds 0.25 / 0.35 / 0.45 / 0.55, pooled over the seven vines.
   Rule: at 15 Hz, D/G and e both fall at every step of the threshold in >= 5 of 6 sets -> "holds within a detector";
   e rises with the threshold in >= 3 sets -> "does not hold within a detector"; otherwise report.
   Descriptive (not in the rule): duplicates per trajectory that received a track, D/(G - M).
A  Deep OC-SORT with and without appearance embeddings on the reference boxes: runs/error_sources_1120/oracle_deepocsort
   (embeddings on, 20 November) against runs/pa_review_1128/oracle_deepocsort_noemb (tools/deepocsort_noemb_1128.py),
   15 Hz (multi-view d1, frontal d2), duplicate classes of oracle_trackers_summary_1120.py (retention 30).
   Rule, per class: embeddings on gives >= 50% fewer -> "appearance reduced them"; < 20% fewer -> "appearance did not
   reduce them within the associator"; otherwise report.
    .venv/bin/python cadence_journal_1119/tools/review_runs_readout_1128.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
RUN = ROOT / "runs/pa_review_1128"
sys.path.insert(0, str(ROOT / "grapemots-protocol/cadence2026_0919/tools"))
from decompose_count_error import decompose  # noqa: E402

VINES = [f"PathPlanning_{i}" for i in range(2, 9)]
SETS = ["crop_s0", "crop_s1", "crop_s2", "whole_s0", "whole_s1", "whole_s2"]
TH = ["0.25", "0.35", "0.45", "0.55"]
out = {}

# ------------------------------------------------------------------ O
R = {(s, v): json.loads((RUN / f"op/{s}__{v}.json").read_text()) for s in SETS for v in VINES}
assert all(r["check"]["same"] for r in R.values()), "threshold 0.25 does not reproduce the stored arms"
GT = sum(R[(SETS[0], v)]["G_full"] for v in VINES)
assert GT == 472
O = {}
for s in SETS:
    rows = {}
    for t in TH:
        st_ = [R[(s, v)]["thresholds"][t]["stats"] for v in VINES]
        tp = sum(x["tp"] for x in st_); ref = sum(x["reference_boxes"] for x in st_)
        det = sum(x["tp"] + x["loc"] + x["loc_extra"] + x["bkg"] for x in st_)
        arm = {}
        for d in ("1", "2", "4", "8"):
            a = {k: sum(R[(s, v)]["thresholds"][t]["arms"][d][k] for v in VINES) for k in ("P", "U", "D", "M")}
            arm[d] = dict(e=round(a["P"] / GT - 1, 4), U=round(a["U"] / GT, 4), D=round(a["D"] / GT, 4),
                          M=round(a["M"] / GT, 4), D_per_covered=round(a["D"] / (GT - a["M"]), 4))
        rows[t] = dict(recall=round(tp / ref, 4), precision=round(tp / det, 4), arms=arm)
    mono = lambda key: all(rows[TH[i + 1]]["arms"]["1"][key] < rows[TH[i]]["arms"]["1"][key] for i in range(3))  # noqa: E731
    O[s] = dict(rows=rows, D_falls=mono("D"), e_falls=mono("e"), D_per_covered_falls=mono("D_per_covered"),
                e_rises=rows["0.55"]["arms"]["1"]["e"] > rows["0.25"]["arms"]["1"]["e"])
n_both = sum(O[s]["D_falls"] and O[s]["e_falls"] for s in SETS)
n_rise = sum(O[s]["e_rises"] for s in SETS)
out["O"] = dict(sets=O, both_fall=n_both, e_rises=n_rise,
                D_per_covered_falls=sum(O[s]["D_per_covered_falls"] for s in SETS),
                verdict="holds within a detector" if n_both >= 5 else
                ("does not hold within a detector" if n_rise >= 3 else "report"),
                range_15Hz={k: [min(O[s]["rows"][t][k] for s in SETS) for t in ("0.25", "0.55")] +
                            [max(O[s]["rows"][t][k] for s in SETS) for t in ("0.25", "0.55")] for k in ("recall", "precision")})

# ------------------------------------------------------------------ A
SUMMARY = HERE / "tools/oracle_trackers_summary_1120.py"
ns: dict = {"__file__": str(SUMMARY), "__name__": "oracle_trackers_head"}
exec(SUMMARY.read_text().split("GF = {v:")[0], ns)
classify = ns["classify"]
SRC = {"embeddings_on": lambda v, d: ROOT / f"runs/error_sources_1120/oracle_deepocsort/tracks/{v}_s0_d{d}.json",
       "embeddings_off": lambda v, d: RUN / f"oracle_deepocsort_noemb/tracks/{v}_s0_d{d}.json"}
VID = [f"NoPathPlanning_{i}" for i in range(1, 4)] + VINES
step = lambda v: 2 if v.startswith("No") else 1  # noqa: E731
if all(SRC["embeddings_off"](v, step(v)).exists() for v in VID):
    A = {}
    for k, src in SRC.items():
        agg = {"multi_view": Counter(), "frontal": Counter()}
        for v in VID:
            r = json.loads(src(v, step(v)).read_text())["videos"][0]
            r.setdefault("video", v)
            g = "frontal" if v.startswith("No") else "multi_view"
            t = decompose(r, 0.5, 1)
            agg[g]["P"] += t["P"]; agg[g]["G"] += len({x for f in r["frame_gt_ids"] for x in f})
            agg[g].update(classify(r, 30))
        A[k] = {g: dict(e=round(c["P"] / c["G"] - 1, 4), switch_in_view=c.get("switch_in_view", 0),
                        reentry=c.get("reentry_beyond_buffer", 0), short_gap=c.get("short_occlusion", 0))
                for g, c in agg.items()}
    red = {c: round(1 - A["embeddings_on"]["multi_view"][c] / A["embeddings_off"]["multi_view"][c], 4)
           for c in ("switch_in_view", "reentry")}
    # how often the embeddings changed anything at all: identical per-frame output, and the count per run
    differ, dP = 0, 0
    for v in VID:
        for d in (1, 2, 4, 8):
            ra = json.loads(SRC["embeddings_on"](v, d).read_text())["videos"][0]
            rb = json.loads(SRC["embeddings_off"](v, d).read_text())["videos"][0]
            if ra["frame_predicted_ids"] != rb["frame_predicted_ids"] or ra["frame_predicted_boxes"] != rb["frame_predicted_boxes"]:
                differ += 1
            ra.setdefault("video", v); rb.setdefault("video", v)
            dP = max(dP, abs(decompose(ra, 0.5, 1)["P"] - decompose(rb, 0.5, 1)["P"]))
    same_runs = dict(runs=4 * len(VID), differing=differ, max_abs_count_difference=dP)
    rd = lambda x: ("appearance reduced them" if x >= 0.5 else  # noqa: E731
                    ("appearance did not reduce them within the associator" if x < 0.2 else "report"))
    out["A"] = dict(runs=A, reduction_multi_view=red, verdict={c: rd(x) for c, x in red.items()}, per_run=same_runs)
else:
    out["A"] = "incomplete"

dest = HERE / "results/review_runs_1128.json"
dest.write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({"O": {k: out["O"][k] for k in ("both_fall", "e_rises", "D_per_covered_falls", "verdict", "range_15Hz")},
                  "A": out["A"] if isinstance(out["A"], str) else {k: out["A"][k] for k in ("reduction_multi_view", "verdict", "per_run")}},
                 indent=1))
